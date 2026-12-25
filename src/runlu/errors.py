"""A fixed random sample of test commands that at least one of the two best models got wrong.

    python -m runlu.errors            # prints the sample with both answers
    python -m runlu.errors --counts   # checks results/errors.json and prints its counts

The classes in results/errors.json were given by reading each command, not by a rule.
"""

import argparse
import json
import random
from collections import Counter

from runlu import data
from runlu.run import PREDICTIONS, ROOT, read_predictions
from runlu.scoring import drop_ungrounded
from runlu.textform import Parse, render_answer

LABELS = ROOT / "results" / "errors.json"
SEED, SIZE = 2026, 50


def same(gold: Parse, answer: Parse) -> bool:
    return gold.intent == answer.intent and Counter(gold.slots) == Counter(answer.slots)


def sample(encoder: str, lora: str) -> tuple[list[dict], int]:
    """`encoder` and `lora` are run names; the generated answers go through the validator."""
    splits = data.load_splits()
    types = {s.type for u in splits["train"] for s in u.slots}
    left = read_predictions(PREDICTIONS / f"{encoder}-test.jsonl.gz")
    right = read_predictions(PREDICTIONS / f"{lora}-test.jsonl.gz")
    wrong = []
    for u in splits["test"]:
        gold = Parse(u.intent, u.slots)
        a, b = left[u.id], drop_ungrounded(u.text, right[u.id], types)
        if not (same(gold, a) and same(gold, b)):
            wrong.append(
                {
                    "id": u.id,
                    "text": u.text,
                    "gold": render_answer(gold),
                    "encoder": "right" if same(gold, a) else render_answer(a),
                    "lora": "right" if same(gold, b) else render_answer(b),
                }
            )
    picked = sorted(random.Random(SEED).sample(range(len(wrong)), SIZE))
    return [wrong[i] for i in picked], len(wrong)


class StaleSample(SystemExit):
    """The models were trained again, so the commands that were read are not their errors."""


def counts_or_saved(labels: dict) -> dict:
    """After a new training run: the counts of the answers that were read, with a warning."""
    try:
        return counts(labels)
    except StaleSample as stale:
        print(f"WARNING: {stale}; the report keeps the counts of the runs that were read")
        return labels["counts"]


def counts(labels: dict) -> dict:
    """Checks the labelled file against the answers and counts classes."""
    rows, total = sample(labels["encoder"], labels["lora"])
    given = labels["classes"]
    if set(given) != {r["id"] for r in rows}:
        raise StaleSample("results/errors.json is not about the sample these answers give")
    unknown = set(given.values()) - set(labels["meaning"])
    if unknown:
        raise SystemExit(f"classes without a meaning: {sorted(unknown)}")
    return {
        "commands_with_an_error": total,
        "sample": len(rows),
        "encoder_only": sum(r["lora"] == "right" for r in rows),
        "lora_only": sum(r["encoder"] == "right" for r in rows),
        "both": sum(r["encoder"] != "right" and r["lora"] != "right" for r in rows),
        "classes": {name: list(given.values()).count(name) for name in labels["meaning"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder", help="a run; the default is the one the classes are about")
    parser.add_argument("--lora")
    parser.add_argument("--counts", action="store_true")
    args = parser.parse_args()
    labels = json.loads(LABELS.read_text())
    if args.counts:
        print(json.dumps(counts(labels), indent=2, ensure_ascii=False))
        return
    rows, total = sample(args.encoder or labels["encoder"], args.lora or labels["lora"])
    print(f"{total} commands with an error in at least one model; {len(rows)} sampled")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
