"""Joint intent and slot model on a pretrained encoder (the JointBERT layout)."""

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import cross_entropy
from transformers import AutoConfig, AutoModel, AutoTokenizer

from runlu.batching import length_bucketed_batches, padded_width
from runlu.data import Slot, sha256, spans_from_tags
from runlu.device import gpu_memory_gib, release_cache, seed_everything
from runlu.legacy import load_into, read_legacy
from runlu.textform import Parse

IGNORE = -100
MAX_LENGTH = 128


@dataclass(frozen=True)
class LabelMaps:
    intents: list[str]
    tags: list[str]

    @classmethod
    def from_training(cls, train_set) -> "LabelMaps":
        types = sorted({s.type for u in train_set for s in u.slots})
        return cls(
            sorted({u.intent for u in train_set}),
            ["O", *(f"{p}-{t}" for t in types for p in ("B", "I"))],
        )


class JointEncoder(nn.Module):
    """Intent from the first position, one BIO tag from the first piece of each word."""

    def __init__(self, body, intents: int, tags: int, dropout: float = 0.1):
        super().__init__()
        self.body = body
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(body.config.hidden_size, intents)
        self.tag_head = nn.Linear(body.config.hidden_size, tags)

    def forward(self, input_ids, attention_mask):
        hidden = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hidden = self.dropout(hidden)
        return self.intent_head(hidden[:, 0]), self.tag_head(hidden)

    def loss(self, input_ids, attention_mask, intent, tags):
        intent_logits, tag_logits = self(input_ids, attention_mask)
        result = cross_entropy(intent_logits, intent)
        if (tags != IGNORE).any():
            result = result + cross_entropy(
                tag_logits.flatten(0, 1), tags.flatten(), ignore_index=IGNORE
            )
        return result


def first_pieces(word_ids) -> list[tuple[int, int]]:
    """(position, word) for the first piece of each word."""
    seen: set[int] = set()
    found = []
    for position, word in enumerate(word_ids):
        if word is not None and word not in seen:
            seen.add(word)
            found.append((position, word))
    return found


def align_tags(tags, word_ids, maps: LabelMaps) -> list[int]:
    labels = [IGNORE] * len(word_ids)
    for position, word in first_pieces(word_ids):
        labels[position] = maps.tags.index(tags[word])
    return labels


def decode_slots(words, word_ids, tag_ids, maps: LabelMaps) -> tuple[Slot, ...]:
    tags = ["O"] * len(words)
    for position, word in first_pieces(word_ids):
        tags[word] = maps.tags[tag_ids[position]]
    return tuple(spans_from_tags(words, tags))


def load_tokenizer(cfg: dict, **kwargs):
    """`tokenizer` in the config holds settings a model needs but does not ship."""
    return AutoTokenizer.from_pretrained(
        cfg["model"], revision=cfg["revision"], **cfg.get("tokenizer", {}), **kwargs
    )


def load_pretrained(cfg: dict, maps: LabelMaps, device):
    tokenizer = load_tokenizer(cfg)
    kwargs = {} if cfg.get("pooler", False) else {"add_pooling_layer": False}
    old = cfg.get("legacy_weights")
    if old:  # a pickle from before PyTorch 1.6, read with a list of allowed names
        path = Path(hf_hub_download(cfg["model"], old["file"], revision=cfg["revision"]))
        if sha256(path) != old["sha256"]:
            raise ValueError(f"{old['file']} of {cfg['model']} is not the file named in the config")
        config = AutoConfig.from_pretrained(cfg["model"], revision=cfg["revision"])
        body = AutoModel.from_config(config, dtype=torch.float32, **kwargs)
        load_into(body, read_legacy(path), old["prefix"])
    else:
        body = AutoModel.from_pretrained(
            cfg["model"], revision=cfg["revision"], dtype=torch.float32, **kwargs
        )
    model = JointEncoder(body, len(maps.intents), len(maps.tags), cfg["dropout"])
    return tokenizer, model.to(device)


def _tokenize(tokenizer, sentences):
    return tokenizer(
        [list(w) for w in sentences],
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )


def _pad(rows, fill: int) -> torch.Tensor:
    width = padded_width(max(len(r) for r in rows))
    return torch.tensor([list(r) + [fill] * (width - len(r)) for r in rows])


def _parameter_groups(model: JointEncoder, cfg: dict):
    heads, body = [], []
    for name, p in model.named_parameters():
        (heads if "_head" in name else body).append(p)
    return [{"params": body, "lr": cfg["lr"]}, {"params": heads, "lr": cfg["head_lr"]}]


def train(
    model: JointEncoder,
    tokenizer,
    train_set,
    maps: LabelMaps,
    cfg: dict,
    epochs: int,
    seed: int,
    device,
    log=print,
) -> dict:
    """AdamW, linear warm-up and linear decay, the last weights are the result."""
    rng = random.Random(seed)
    enc = _tokenize(tokenizer, [u.words for u in train_set])
    ids = enc["input_ids"]
    tags = [align_tags(u.tags, enc.word_ids(i), maps) for i, u in enumerate(train_set)]
    intents = [maps.intents.index(u.intent) for u in train_set]
    lengths = [len(x) for x in ids]
    size = cfg["batch_size"]
    total = math.ceil(len(ids) / size) * epochs
    warmup = max(1, round(total * cfg["warmup_fraction"]))
    # The fused version does the same arithmetic; on MPS it is faster and needs less memory.
    fused = torch.device(device).type in ("mps", "cuda")
    optimizer = torch.optim.AdamW(
        _parameter_groups(model, cfg), weight_decay=cfg["weight_decay"], fused=fused
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else (total - s) / max(1, total - warmup),
    )
    model.train()
    started, step, peak = time.perf_counter(), 0, 0.0
    for epoch in range(epochs):
        running, batches = 0.0, 0
        for batch in length_bucketed_batches(lengths, size, rng):
            x = _pad([ids[i] for i in batch], tokenizer.pad_token_id)
            mask = _pad([[1] * lengths[i] for i in batch], 0)
            loss = model.loss(
                x.to(device),
                mask.to(device),
                torch.tensor([intents[i] for i in batch]).to(device),
                _pad([tags[i] for i in batch], IGNORE).to(device),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running, batches, step = running + loss.item(), batches + 1, step + 1
            peak = max(peak, gpu_memory_gib(device) or 0.0)
            release_cache(device, limit_gib=6.0)
        log(
            f"epoch {epoch + 1}/{epochs} loss {running / batches:.4f} "
            f"{time.perf_counter() - started:.0f}s",
            flush=True,
        )
    return {"steps": step, "train_seconds": time.perf_counter() - started, "peak_gpu_gib": peak}


@torch.no_grad()
def predict(
    model: JointEncoder, tokenizer, sentences, maps: LabelMaps, device, batch_size: int = 64
) -> list[Parse]:
    """Answers in the order of `sentences` (each one is a tuple of words)."""
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    answers: list[Parse | None] = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        enc = _tokenize(tokenizer, [sentences[i] for i in chunk])
        x = _pad(enc["input_ids"], tokenizer.pad_token_id).to(device)
        mask = _pad(enc["attention_mask"], 0).to(device)
        intent_logits, tag_logits = model(x, mask)
        intents = intent_logits.argmax(-1).tolist()
        tag_ids = tag_logits.argmax(-1).tolist()
        for row, i in enumerate(chunk):
            slots = decode_slots(sentences[i], enc.word_ids(row), tag_ids[row], maps)
            answers[i] = Parse(maps.intents[intents[row]], slots)
    return answers


def save(model: JointEncoder, tokenizer, maps: LabelMaps, cfg: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "model.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, weights)
    model.body.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    (folder / "runlu.json").write_text(
        json.dumps({"labels": asdict(maps), "config": cfg}, ensure_ascii=False, indent=2)
    )
    return weights


def load(folder: Path, device):
    meta = json.loads((folder / "runlu.json").read_text())
    maps = LabelMaps(**meta["labels"])
    config = AutoConfig.from_pretrained(folder)
    kwargs = {} if meta["config"].get("pooler", False) else {"add_pooling_layer": False}
    model = JointEncoder(
        AutoModel.from_config(config, **kwargs),
        len(maps.intents),
        len(maps.tags),
        meta["config"]["dropout"],
    )
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return AutoTokenizer.from_pretrained(folder), model.to(device).eval(), maps


def prepare(cfg: dict, train_set, seed: int, device):
    seed_everything(seed)
    maps = LabelMaps.from_training(train_set)
    return *load_pretrained(cfg, maps, device), maps
