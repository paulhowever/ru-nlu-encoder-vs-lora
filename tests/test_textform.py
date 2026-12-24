import pytest

from runlu import data
from runlu.data import Slot
from runlu.textform import Parse, parse_answer, render_answer


def test_answer_line_round_trip():
    parse = Parse("alarm_set", (Slot("time", "пять утра"), Slot("date", "этой неделе")))
    line = render_answer(parse)
    assert line == "alarm_set | time: пять утра | date: этой неделе"
    assert parse_answer(line) == parse


def test_answer_without_slots():
    assert parse_answer("general_joke") == Parse("general_joke", ())


def test_broken_pieces_are_dropped_not_guessed():
    # No colon, an empty value, an empty type: none of them is a slot.
    assert parse_answer("alarm_set | time | date: | : утро | time: утро") == Parse(
        "alarm_set", (Slot("time", "утро"),)
    )


def test_empty_answer_has_an_empty_intent():
    assert parse_answer("  \n") == Parse("", ())


@pytest.mark.skipif(not data.archive_path().exists(), reason="run `make data` first")
def test_round_trip_on_the_whole_dataset():
    for part in data.load_splits().values():
        for u in part:
            gold = Parse(u.intent, u.slots)
            assert parse_answer(render_answer(gold)) == gold
