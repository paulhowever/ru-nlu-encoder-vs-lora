"""One scorer for every model: intent accuracy, slot F1, exact match, invented slots.

A slot is a pair (type, value). Two answers are compared as multisets of such pairs, so a
tagger and a generator are judged by the same rule. A value is grounded when it is a run of
whole words of the utterance; a value used more often than the utterance holds it is invented.
"""

from collections import Counter
from dataclasses import astuple, dataclass
from functools import lru_cache

import numpy as np

from runlu.data import Slot
from runlu.textform import Parse

METRICS = ("intent_accuracy", "slot_f1", "exact_match")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 2026


@dataclass(frozen=True)
class Counts:
    intent: int
    exact: int
    tp: int
    fp: int
    fn: int
    invented: int


def _occurrences(words: list[str], value: list[str]) -> int:
    if not value:
        return 0
    return sum(words[i : i + len(value)] == value for i in range(len(words) - len(value) + 1))


def invented_slots(text: str, slots) -> list[Slot]:
    """Slots whose value the utterance does not hold (or holds fewer times than claimed)."""
    words = text.split()
    used: Counter[str] = Counter()
    invented = []
    for slot in slots:
        used[slot.value] += 1
        if used[slot.value] > _occurrences(words, slot.value.split()):
            invented.append(slot)
    return invented


def drop_ungrounded(text: str, parse: Parse, known_types=None) -> Parse:
    """The validator in code: drop invented values and, if given a list, unknown slot types."""
    bad = Counter(invented_slots(text, parse.slots))
    kept = []
    for slot in reversed(parse.slots):  # the later copies of a repeated value are the invented
        if bad[slot] > 0:
            bad[slot] -= 1
        elif known_types is None or slot.type in known_types:
            kept.append(slot)
    return Parse(parse.intent, tuple(reversed(kept)))


def utterance_counts(text: str, gold: Parse, pred: Parse) -> Counts:
    g, p = Counter(gold.slots), Counter(pred.slots)
    tp = (g & p).total()
    intent = int(gold.intent == pred.intent)
    return Counts(
        intent=intent,
        exact=int(intent and g == p),
        tp=tp,
        fp=p.total() - tp,
        fn=g.total() - tp,
        invented=len(invented_slots(text, pred.slots)),
    )


def _f1(tp, fp, fn):
    return np.divide(
        2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0
    )


def score(texts, golds, preds) -> dict:
    counts = [utterance_counts(t, g, p) for t, g, p in zip(texts, golds, preds, strict=True)]
    intent, exact, tp, fp, fn, invented = np.array([astuple(c) for c in counts]).sum(axis=0)
    predicted = int(tp + fp)
    return {
        "utterances": len(counts),
        "intent_accuracy": float(intent / len(counts)),
        "slot_f1": float(_f1(np.array([tp]), np.array([fp]), np.array([fn]))[0]),
        "exact_match": float(exact / len(counts)),
        "predicted_slots": predicted,
        "invented_slots": int(invented),
        "invented_share": float(invented / predicted) if predicted else 0.0,
        # The looser reading: the value is not even a piece of the text.
        "not_a_substring": sum(
            s.value not in t for t, p in zip(texts, preds, strict=True) for s in p.slots
        ),
    }


def _metric(sums: np.ndarray, metric: str, n: int) -> np.ndarray:
    """`sums` has the six counts in its last axis."""
    if metric == "slot_f1":
        return _f1(sums[..., 2], sums[..., 3], sums[..., 4])
    return sums[..., {"intent_accuracy": 0, "exact_match": 1}[metric]] / n


@lru_cache(maxsize=4)
def _resamples(n: int, samples: int) -> np.ndarray:
    """How many times each of `n` utterances is in each resample. Same seed, so drawn once."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    parts = [
        rng.multinomial(n, np.full(n, 1 / n), size=min(500, samples - start)).astype(np.uint16)
        for start in range(0, samples, 500)
    ]
    return np.concatenate(parts)


def _resampled(groups, metric: str, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Per group of seeds: the seed mean on the full set and on each resampled set.

    Each resample is a vector of utterance weights, the same for every group, so differences
    between groups are paired. Work goes in chunks to keep memory small.
    """
    tables = [np.array([[astuple(c) for c in seed] for seed in g], dtype=float) for g in groups]
    n = tables[0].shape[1]
    if any(t.shape[1] != n for t in tables):
        raise ValueError("a paired comparison needs the same utterances on both sides")
    points = np.array([_metric(t.sum(axis=1), metric, n).mean() for t in tables])
    drawn = _resamples(n, samples)
    chunks = []
    for start in range(0, samples, 500):
        weights = drawn[start : start + 500].astype(float)
        chunks.append([_metric(weights @ t, metric, n).mean(axis=0) for t in tables])
    return points, np.concatenate(chunks, axis=1)


def bootstrap_interval(seed_counts, metric: str, samples: int = BOOTSTRAP_SAMPLES):
    """95% interval over test utterances for the mean of the seeds."""
    _, values = _resampled([seed_counts], metric, samples)
    low, high = np.percentile(values[0], [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap(a, b, metric: str, samples: int = BOOTSTRAP_SAMPLES) -> dict:
    """`a - b` on the same resampled utterances: the difference and its 95% interval."""
    points, values = _resampled([a, b], metric, samples)
    low, high = np.percentile(values[0] - values[1], [2.5, 97.5])
    return {"difference": float(points[0] - points[1]), "low": float(low), "high": float(high)}
