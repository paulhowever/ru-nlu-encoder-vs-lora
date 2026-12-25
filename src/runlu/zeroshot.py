"""No training at all: a 3B model behind a local ollama, a prompt and a JSON schema.

python -m runlu.zeroshot --config configs/qwen2.5-3b-zeroshot.yaml
"""

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

import yaml

from runlu import data
from runlu.data import Slot
from runlu.run import PREDICTIONS, RUNS, base_row, current_commit, score_part, write_predictions
from runlu.scoring import drop_ungrounded
from runlu.textform import Parse

URL = "http://localhost:11434"
SAMPLE_SEED = 2026

CONTEXT = 2048
SYSTEM = """Ты разбираешь короткие русские команды голосового помощника.
Выбери одно намерение (intent) и найди слоты (slots).
Значение слота — слова команды, скопированные дословно, в той же форме и в том же порядке.
Не добавляй того, чего в команде нет. Если слотов нет, верни пустой список.

Намерения: {intents}

Типы слотов: {types}"""


def fixed_sample(items, size: int) -> list:
    picked = sorted(random.Random(SAMPLE_SEED).sample(range(len(items)), size))
    return [items[i] for i in picked]


def answer_schema(intents, types) -> dict:
    slot = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": list(types)},
            "value": {"type": "string"},
        },
        "required": ["type", "value"],
    }
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(intents)},
            "slots": {"type": "array", "items": slot},
        },
        "required": ["intent", "slots"],
    }


def read_json_answer(text: str) -> Parse:
    """An answer that is not valid JSON counts as an empty one."""
    try:
        answer = json.loads(text)
        slots = [Slot(s["type"], " ".join(s["value"].split())) for s in answer["slots"]]
        return Parse(answer["intent"], tuple(s for s in slots if s.value))
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return Parse("", ())


def _post(path: str, body: dict) -> dict:
    request = urllib.request.Request(
        URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/qwen2.5-3b-zeroshot.yaml")
    parser.add_argument("--limit", type=int, help="fewer utterances, print only")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    commit = current_commit(allow_dirty=bool(args.limit))
    splits = data.load_splits()
    intents = sorted({u.intent for u in splits["train"]})
    types = sorted({s.type for u in splits["train"] for s in u.slots})
    sample = fixed_sample(splits["test"], cfg["sample"])[: args.limit]
    system = SYSTEM.format(intents=", ".join(intents), types=", ".join(types))
    started, raw, prompt_tokens, cut = time.perf_counter(), [], 0, 0
    for u in sample:
        reply = _post(
            "/api/chat",
            {
                "model": cfg["model"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": u.text},
                ],
                "format": answer_schema(intents, types),
                "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": CONTEXT, "num_predict": 256},
            },
        )
        raw.append(reply["message"]["content"])
        prompt_tokens = max(prompt_tokens, reply["prompt_eval_count"])
        cut += reply.get("done_reason") == "length"
        if prompt_tokens + 256 > CONTEXT:
            raise SystemExit(f"a prompt of {prompt_tokens} tokens does not fit the context")
    wall = time.perf_counter() - started
    parses = [read_json_answer(r) for r in raw]
    checked = [drop_ungrounded(u.text, p, set(types)) for u, p in zip(sample, parses, strict=True)]
    row = base_row(cfg, 0.0, 0, 0, "ollama (Metal)", commit)
    row |= {
        "epochs": 0,
        "longest_prompt_tokens": prompt_tokens,
        "answers_cut_at_the_limit": cut,
        "config": cfg,
        "test_sample": score_part(sample, parses),
        "test_sample_validated": score_part(sample, checked),
        "wall_seconds": wall,
    }
    print(json.dumps(row["test_sample"], indent=2))
    if args.limit:
        print(f"longest prompt {prompt_tokens} tokens, {cut} answers cut")
        for u, r in zip(sample, raw, strict=True):
            print(u.text, "|", r)
        return
    write_predictions(
        PREDICTIONS / f"{row['run']}-test_sample.jsonl.gz", [u.id for u in sample], parses, raw
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{row['run']}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
