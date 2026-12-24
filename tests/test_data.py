"""Data checks. The ones marked `needs_data` run only where the archive is downloaded."""

import pytest

from runlu import data
from runlu.data import Slot, parse_annotation, spans_from_tags, stratified_subset

needs_data = pytest.mark.skipif(
    not data.archive_path().exists(), reason="run `make data` first (40 MB download)"
)


def test_parse_annotation_gives_words_tags_and_slots():
    words, tags, slots = parse_annotation(
        "разбуди меня в [time : пять утра] на [date : этой неделе]"
    )
    assert words == ["разбуди", "меня", "в", "пять", "утра", "на", "этой", "неделе"]
    assert tags == ["O", "O", "O", "B-time", "I-time", "O", "B-date", "I-date"]
    assert slots == [Slot("time", "пять утра"), Slot("date", "этой неделе")]


def test_adjacent_slots_of_one_type_stay_apart():
    words, tags, slots = parse_annotation("[person : анна] [person : иван]")
    assert tags == ["B-person", "B-person"]
    assert spans_from_tags(words, tags) == slots


def test_spans_from_tags_starts_a_slot_on_a_stray_inside_tag():
    assert spans_from_tags(["в", "пять", "утра"], ["O", "I-time", "I-time"]) == [
        Slot("time", "пять утра")
    ]


def test_spans_from_tags_splits_when_the_type_changes():
    assert spans_from_tags(["а", "б"], ["B-time", "I-date"]) == [
        Slot("time", "а"),
        Slot("date", "б"),
    ]


@needs_data
def test_archive_checksum_and_split_sizes():
    assert data.sha256(data.archive_path()) == data.ARCHIVE_SHA256
    splits = data.load_splits()
    assert {k: len(v) for k, v in splits.items()} == {"train": 11514, "dev": 2033, "test": 2974}
    everything = [u for part in splits.values() for u in part]
    assert len({u.intent for u in everything}) == 60
    assert len({s.type for u in everything for s in u.slots}) == 55
    assert len({u.id for u in everything}) == len(everything)


@needs_data
def test_tags_and_slots_agree_on_every_utterance():
    for part in data.load_splits().values():
        for u in part:
            assert len(u.words) == len(u.tags)
            assert spans_from_tags(u.words, u.tags) == list(u.slots)


@needs_data
def test_subsets_are_nested_fixed_and_stratified():
    train = data.load_splits()["train"]
    subsets = {f: stratified_subset(train, f) for f in (0.01, 0.1, 0.3, 1.0)}
    assert [len(subsets[f]) for f in (0.01, 0.1, 0.3, 1.0)] == [115, 1151, 3454, 11514]
    ids = {f: {u.id for u in s} for f, s in subsets.items()}
    assert ids[0.01] < ids[0.1] < ids[0.3] < ids[1.0]
    assert ids[0.1] == {u.id for u in stratified_subset(train, 0.1)}
    total = sum(u.intent == "calendar_set" for u in train)
    part = sum(u.intent == "calendar_set" for u in subsets[0.1])
    assert abs(part - total * 0.1) <= 1
