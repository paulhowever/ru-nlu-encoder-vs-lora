"""MASSIVE 1.1, locale ru-RU: download, checksum, parsing, fixed training subsets."""

import hashlib
import json
import os
import random
import re
import tarfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ARCHIVE_URL = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
)
ARCHIVE_SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
MEMBER = "1.1/data/ru-RU.jsonl"
SPLIT_SIZES = {"train": 11514, "dev": 2033, "test": 2974}
SUBSET_SEED = 2026

_SLOT = re.compile(r"\[\s*([^\[\]:]+?)\s*:\s*([^\[\]]*?)\s*\]")


@dataclass(frozen=True)
class Slot:
    type: str
    value: str


@dataclass(frozen=True)
class Utterance:
    id: str
    text: str
    intent: str
    words: tuple[str, ...]
    tags: tuple[str, ...]
    slots: tuple[Slot, ...]


def data_dir() -> Path:
    return Path(os.environ.get("RUNLU_DATA", Path(__file__).resolve().parents[2] / "data"))


def archive_path() -> Path:
    return data_dir() / "massive-1.1.tar.gz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> Path:
    """Fetch the archive once and refuse it if the checksum differs."""
    path = archive_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(ARCHIVE_URL, partial)
        partial.rename(path)
    actual = sha256(path)
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"{path}: SHA-256 is {actual}, expected {ARCHIVE_SHA256}")
    return path


def parse_annotation(annotated: str) -> tuple[list[str], list[str], list[Slot]]:
    """Split `в [time : пять утра]` into words, BIO tags and slots."""
    words: list[str] = []
    tags: list[str] = []
    slots: list[Slot] = []
    cursor = 0
    for match in _SLOT.finditer(annotated):
        outside = annotated[cursor : match.start()].split()
        words += outside
        tags += ["O"] * len(outside)
        slot_type, value = match.group(1), match.group(2).split()
        words += value
        tags += [f"B-{slot_type}"] + [f"I-{slot_type}"] * (len(value) - 1)
        slots.append(Slot(slot_type, " ".join(value)))
        cursor = match.end()
    outside = annotated[cursor:].split()
    return words + outside, tags + ["O"] * len(outside), slots


def spans_from_tags(words, tags) -> list[Slot]:
    """Read slots back from BIO tags; a stray `I-` starts a new slot."""
    spans: list[tuple[str, list[str]]] = []
    previous = "O"
    for word, tag in zip(words, tags, strict=True):
        if tag != "O":
            prefix, slot_type = tag.split("-", 1)
            if prefix == "I" and previous != "O" and previous[2:] == slot_type:
                spans[-1][1].append(word)
            else:
                spans.append((slot_type, [word]))
        previous = tag
    return [Slot(t, " ".join(value)) for t, value in spans]


@lru_cache(maxsize=1)
def load_splits() -> dict[str, tuple[Utterance, ...]]:
    """Read the official splits straight from the verified archive."""
    parts: dict[str, list[Utterance]] = {name: [] for name in SPLIT_SIZES}
    with tarfile.open(download()) as tar:
        for line in tar.extractfile(MEMBER):
            row = json.loads(line)
            words, tags, slots = parse_annotation(row["annot_utt"])
            if words != row["utt"].split():
                raise ValueError(f"utterance {row['id']}: annotation does not match the text")
            parts[row["partition"]].append(
                Utterance(
                    row["id"],
                    " ".join(words),
                    row["intent"],
                    tuple(words),
                    tuple(tags),
                    tuple(slots),
                )
            )
    sizes = {name: len(rows) for name, rows in parts.items()}
    if sizes != SPLIT_SIZES:
        raise ValueError(f"split sizes are {sizes}, expected {SPLIT_SIZES}")
    return {name: tuple(rows) for name, rows in parts.items()}


def stratified_subset(train, fraction: float, seed: int = SUBSET_SEED) -> list[Utterance]:
    """A fixed subset with the intent mix of `train`; a smaller one lies inside a larger one.

    Utterances of each intent are shuffled and spread evenly over [0, 1); the subset is the
    prefix. At 1% this leaves the rarest intents out, as real sparse labelling would.
    """
    by_intent = defaultdict(list)
    for u in train:
        by_intent[u.intent].append(u)
    rng = random.Random(seed)
    ranked = []
    for intent in sorted(by_intent):
        rows = sorted(by_intent[intent], key=lambda u: int(u.id))
        rng.shuffle(rows)
        offset = rng.random()
        ranked += [((i + offset) / len(rows), u.id, u) for i, u in enumerate(rows)]
    ranked.sort(key=lambda item: item[:2])
    return [u for _, _, u in ranked[: round(len(train) * fraction)]]


if __name__ == "__main__":
    print({name: len(rows) for name, rows in load_splits().items()})
