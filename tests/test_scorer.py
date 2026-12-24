"""Hand-made cases for the one scorer every model goes through."""

import math

import numpy as np

from runlu.data import Slot
from runlu.scoring import (
    bootstrap_interval,
    drop_ungrounded,
    invented_slots,
    paired_bootstrap,
    score,
    utterance_counts,
)
from runlu.textform import Parse

TEXT = "разбуди меня в пять утра на этой неделе"
GOLD = Parse("alarm_set", (Slot("time", "пять утра"), Slot("date", "этой неделе")))


def test_perfect_answer_in_another_slot_order():
    same = Parse("alarm_set", tuple(reversed(GOLD.slots)))
    c = utterance_counts(TEXT, GOLD, same)
    assert (c.intent, c.exact, c.tp, c.fp, c.fn, c.invented) == (1, 1, 2, 0, 0, 0)


def test_wrong_border_is_one_false_positive_and_one_miss():
    pred = Parse("alarm_set", (Slot("time", "пять"), Slot("date", "этой неделе")))
    c = utterance_counts(TEXT, GOLD, pred)
    assert (c.intent, c.exact, c.tp, c.fp, c.fn, c.invented) == (1, 0, 1, 1, 1, 0)


def test_right_value_with_a_wrong_type_is_wrong():
    pred = Parse("alarm_set", (Slot("date", "пять утра"), Slot("date", "этой неделе")))
    c = utterance_counts(TEXT, GOLD, pred)
    assert (c.exact, c.tp, c.fp, c.fn) == (0, 1, 1, 1)


def test_wrong_intent_with_right_slots_is_not_an_exact_match():
    c = utterance_counts(TEXT, GOLD, Parse("alarm_query", GOLD.slots))
    assert (c.intent, c.exact, c.tp, c.fp, c.fn) == (0, 0, 2, 0, 0)


def test_invented_slot_is_a_false_positive_and_is_counted():
    pred = Parse("alarm_set", (*GOLD.slots, Slot("person", "анна")))
    c = utterance_counts(TEXT, GOLD, pred)
    assert (c.exact, c.tp, c.fp, c.fn, c.invented) == (0, 2, 1, 0, 1)


def test_invented_means_not_a_run_of_whole_words():
    # Another word form, a piece of a word, and words that are not next to each other.
    for value in ("этой неделю", "недел", "пять неделе"):
        assert invented_slots(TEXT, [Slot("date", value)]) == [Slot("date", value)]
    assert invented_slots(TEXT, [Slot("date", "этой неделе")]) == []


def test_repeated_substring_is_counted_once_per_occurrence():
    text = "позвони маме а потом ещё раз маме"
    one = Parse("call", (Slot("person", "маме"),))
    two = Parse("call", (Slot("person", "маме"), Slot("person", "маме")))
    c = utterance_counts(text, two, one)
    assert (c.tp, c.fp, c.fn, c.exact) == (1, 0, 1, 0)
    c = utterance_counts(text, one, two)
    assert (c.tp, c.fp, c.fn, c.exact, c.invented) == (1, 1, 0, 0, 0)
    # A third «маме» has no third occurrence in the text, so it is invented.
    three = Parse("call", two.slots + (Slot("person", "маме"),))
    assert utterance_counts(text, two, three).invented == 1


def test_validator_drops_only_what_the_text_does_not_hold():
    pred = Parse("alarm_set", (*GOLD.slots, Slot("person", "анна")))
    assert drop_ungrounded(TEXT, pred) == GOLD


def test_validator_drops_an_unknown_slot_type():
    pred = Parse("alarm_set", (Slot("clock", "пять утра"),))
    assert drop_ungrounded(TEXT, pred, known_types={"time"}) == Parse("alarm_set", ())


def test_score_on_a_small_set():
    texts = [TEXT, "привет"]
    golds = [GOLD, Parse("general_greet", ())]
    preds = [Parse("alarm_set", (GOLD.slots[0],)), Parse("general_greet", ())]
    s = score(texts, golds, preds)
    assert s["intent_accuracy"] == 1.0
    assert s["exact_match"] == 0.5
    assert math.isclose(s["slot_f1"], 2 / 3)
    assert s["invented_slots"] == 0 and s["predicted_slots"] == 1
    assert s["invented_share"] == 0.0


def test_score_with_no_predicted_slots_at_all():
    s = score([TEXT], [GOLD], [Parse("alarm_set", ())])
    assert s["slot_f1"] == 0.0 and s["invented_share"] == 0.0


def test_bootstrap_interval_holds_the_mean_and_is_fixed_by_the_seed():
    counts = [utterance_counts(TEXT, GOLD, GOLD if i % 4 else Parse("x", ())) for i in range(400)]
    low, high = bootstrap_interval([counts], "exact_match", samples=500)
    assert 0.70 < low < 0.75 < high < 0.80
    assert (low, high) == bootstrap_interval([counts], "exact_match", samples=500)


def test_interval_over_seeds_uses_the_seed_mean():
    right = [utterance_counts(TEXT, GOLD, GOLD)] * 50
    wrong = [utterance_counts(TEXT, GOLD, Parse("x", ()))] * 50
    assert bootstrap_interval([right, wrong], "exact_match", samples=100) == (0.5, 0.5)


def test_paired_bootstrap_sees_a_difference_between_paired_answers():
    good = [utterance_counts(TEXT, GOLD, GOLD) for _ in range(200)]
    worse = [
        utterance_counts(TEXT, GOLD, Parse("x", ()) if i % 10 == 0 else GOLD) for i in range(200)
    ]
    d = paired_bootstrap([good], [worse], "exact_match", samples=500)
    assert np.isclose(d["difference"], 0.1)
    assert 0 < d["low"] < 0.1 < d["high"]
