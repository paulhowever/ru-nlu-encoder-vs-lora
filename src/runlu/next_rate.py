"""The learning rate to try next: a best rate at the edge of the range is not a tuned one.

    python -m runlu.next_rate rubert-tiny2

Prints the next point of a 1-2-5 ladder beyond the edge where the best dev exact match sits, or
nothing once the best rate has a worse neighbour on both sides.
"""

import argparse
import json

from runlu.run import SWEEPS


def next_rate(scores: dict[float, float]) -> float | None:
    """`scores` maps a learning rate to its score; a tie goes to the smaller rate."""
    best = max(sorted(scores), key=scores.get)
    ladder = [m * 10.0**e for e in range(-8, 0) for m in (1, 2, 5)]
    if best == max(scores):
        return min(r for r in ladder if r > best * 1.01)
    if best == min(scores):
        return max(r for r in ladder if r < best * 0.99)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    name = parser.parse_args().name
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
