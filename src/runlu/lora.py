"""Qwen3 + LoRA through `peft`: the model writes the answer line, loss on the answer only."""

import math
import random
import time

import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

from runlu.batching import length_bucketed_batches, padded_width
from runlu.data import Utterance
from runlu.device import gpu_memory_gib, release_cache, seed_everything, synchronize
from runlu.textform import Parse, render_answer

PROMPT = "Разбери команду: {text}"
END = "<|im_end|>"


def build_prompt(tokenizer, text: str) -> str:
    """The chat template with the thinking mode off."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(text=text)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_example(tokenizer, u: Utterance) -> tuple[list[int], int]:
    """Token ids of prompt + answer, and where the answer starts."""
    prompt = tokenizer(build_prompt(tokenizer, u.text), add_special_tokens=False).input_ids
    answer = render_answer(Parse(u.intent, u.slots)) + END
    return prompt + tokenizer(answer, add_special_tokens=False).input_ids, len(prompt)


def load_base(name: str, revision: str, device, dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
    return tokenizer, model.to(device)


def add_lora(model, cfg: dict):
    # Imported here: serving a merged model does not need peft.
    from peft import LoraConfig, get_peft_model

    return get_peft_model(
        model,
        LoraConfig(
            r=cfg["r"],
            lora_alpha=cfg["alpha"],
            lora_dropout=cfg["dropout"],
            target_modules=cfg["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )


def answer_loss(model, batch, pad_id: int, device) -> torch.Tensor:
    """Cross-entropy over answer tokens; logits are computed only where a label exists."""
    width = padded_width(max(len(ids) for ids, _ in batch))
    ids = torch.full((len(batch), width), pad_id)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    is_answer = torch.zeros((len(batch), width), dtype=torch.bool)
    for row, (tokens, start) in enumerate(batch):
        ids[row, : len(tokens)] = torch.tensor(tokens)
        mask[row, : len(tokens)] = 1
        is_answer[row, start : len(tokens)] = True
    rows, cols = is_answer.nonzero(as_tuple=True)
    causal = model.get_base_model()
    hidden = causal.model(input_ids=ids.to(device), attention_mask=mask.to(device))
    picked = hidden.last_hidden_state[rows.to(device), (cols - 1).to(device)]
    return cross_entropy(causal.lm_head(picked).float(), ids[rows, cols].to(device))


def train(
    model,
    tokenizer,
    train_set,
    cfg: dict,
    epochs: int,
    seed: int,
    device,
    max_steps: int | None = None,
    log=print,
) -> dict:
    """Plain loop: AdamW on the adapter, linear warm-up and cosine decay. No early stopping."""
    seed_everything(seed)
    rng = random.Random(seed)
    encoded = [encode_example(tokenizer, u) for u in train_set]
    lengths = [len(ids) for ids, _ in encoded]
    size = cfg["batch_size"]
    total = math.ceil(len(encoded) / size) * epochs
    warmup = max(1, round(total * cfg["warmup_fraction"]))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            (s + 1) / warmup
            if s < warmup
            else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
        ),
    )
    # Half precision has a narrow range: without scaling, small gradients become zero.
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("dtype") == "float16")
    model.train()
    step, running, peak, skipped = 0, 0.0, 0.0, 0
    started = time.perf_counter()
    step_seconds = []
    for epoch in range(epochs):
        for batch in length_bucketed_batches(lengths, size, rng):
            tick = time.perf_counter()
            loss = answer_loss(model, [encoded[i] for i in batch], tokenizer.pad_token_id, device)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()
            skipped += scaler.get_scale() < scale  # an overflow: this step changed nothing
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            step += 1
            peak = max(peak, gpu_memory_gib(device) or 0.0)
            release_cache(device)
            if max_steps:
                synchronize(device)
                step_seconds.append(time.perf_counter() - tick)
                if step == max_steps:
                    return {
                        "step_seconds": step_seconds,
                        "mean_loss": running / step,
                        "peak_gpu_gib": peak,
                        "steps_per_epoch": total // epochs,
                    }
            if step % 50 == 0 or step == total:
                log(
                    f"epoch {epoch + 1}/{epochs} step {step}/{total} "
                    f"loss {running / (step % 50 or 50):.4f} "
                    f"{time.perf_counter() - started:.0f}s",
                    flush=True,
                )
                running = 0.0
    info = {"steps": step, "train_seconds": time.perf_counter() - started, "peak_gpu_gib": peak}
    return info | ({"skipped_steps": skipped} if scaler.is_enabled() else {})


@torch.no_grad()
def generate(
    model, tokenizer, texts, device, batch_size: int = 64, max_new_tokens: int = 128
) -> list[str]:
    """Greedy answers in the order of `texts`; batches are left-padded and sorted by length."""
    model.eval()
    prompts = [build_prompt(tokenizer, t) for t in texts]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    answers = [""] * len(prompts)
    end_id = tokenizer.convert_tokens_to_ids(END)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        inputs = tokenizer(
            [prompts[i] for i in chunk],
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=8,
            padding_side="left",
            add_special_tokens=False,
        ).to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=end_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = out[:, inputs.input_ids.shape[1] :]
        for i, text in zip(
            chunk, tokenizer.batch_decode(new, skip_special_tokens=True), strict=True
        ):
            answers[i] = text.strip()
        release_cache(device)
    return answers
