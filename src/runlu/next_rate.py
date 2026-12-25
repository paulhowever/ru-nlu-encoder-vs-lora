"""The learning rate to try next: a best rate at the edge of the range is not a tuned one.

    python -m runlu.next_rate rubert-tiny2
    python -m runlu.next_rate rubert-tiny2 --epochs 0.01   # the same for the length of training

Prints the next point of a 1-2-5 ladder beyond the edge where the best dev exact match sits, or
nothing once the best rate has a worse neighbour on both sides. Lengths are doubled or halved.
"""

import argparse
import json

from runlu.run import LENGTHS, SWEEPS


def next_rate(scores: dict[float, float]) -> float | None:
    """`scores` maps a learning rate to its score; a tie goes to the smaller rate."""
    best = max(sorted(scores), key=scores.get)
    ladder = [m * 10.0**e for e in range(-8, 0) for m in (1, 2, 5)]
    if best == max(scores):
        return min(r for r in ladder if r > best * 1.01)
    if best == min(scores):
        return max(r for r in ladder if r < best * 0.99)
    return None


def next_length(scores: dict[int, float]) -> int | None:
    """`scores` maps a number of epochs to its score; a tie goes to the shorter run."""
    best = max(sorted(scores), key=scores.get)
    if best == max(scores):
        return best * 2
    if best == min(scores) and best > 1:
        return best // 2
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--epochs", type=float, metavar="SHARE", help="lengths at this share")
    args = parser.parse_args()
    name = args.name
    if args.epochs:
        rows = [json.loads(p.read_text()) for p in LENGTHS.glob(f"{name}-p*.json")]
        lengths = {
            r["epochs"]: r["dev"]["exact_match"] for r in rows if r["train_fraction"] == args.epochs
        }
        print((next_length(lengths) if lengths else None) or "")
        return
    rows = [json.loads(p.read_text()) for p in SWEEPS.glob("*.json")]
    if not any(r["name"] == name for r in rows):
        raise SystemExit(f"no tuning runs of {name} yet")
    rate = next_rate(
        {r["config"]["lr"]: r["dev"]["exact_match"] for r in rows if r["name"] == name}
    )
    if rate:
        print(f"{rate:g}")


if __name__ == "__main__":
    main()
