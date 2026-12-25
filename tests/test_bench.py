import sys

import pytest

from runlu.bench import measure, peak_footprint_gib, percentile, read_vm_stat
from runlu.data import Slot, Utterance
from runlu.textform import Parse


def test_percentile_is_a_measured_value():
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 50) == 50.0 and percentile(values, 95) == 95.0


class Echo:
    """An engine that always answers right."""

    batch = 32

    def __init__(self, gold):
        self.gold = gold
        self.singles = 0

    def answer_one(self, text):
        self.singles += 1
        return self.gold[text]

    def answer_many(self, texts):
        return [self.gold[t] for t in texts]


def test_measure_warms_up_scores_and_reports_both_speeds():
    test = [
        Utterance(str(i), f"в {i}", "x", ("в", str(i)), ("O", "B-time"), (Slot("time", str(i)),))
        for i in range(40)
    ]
    engine = Echo({u.text: Parse(u.intent, u.slots) for u in test})
    r = measure(engine, test, singles=10, warmup=3)
    assert engine.singles == 13
    assert r["test"]["exact_match"] == 1.0 and r["single_requests"] == 10
    assert 0 <= r["p50_ms"] <= r["p95_ms"]
    assert r["requests_per_second"] > 0


@pytest.mark.skipif(sys.platform != "darwin", reason="reads a macOS counter")
def test_peak_footprint_grows_with_a_real_allocation():
    before = peak_footprint_gib()
    block = bytearray(b"x" * (300 << 20))
    assert peak_footprint_gib() - before > 0.25
    del block


def test_swap_reads_are_taken_from_the_right_line():
    text = "Pages free: 10.\nSwapins:                 12345.\nSwapouts:                   99.\n"
    assert read_vm_stat(text) == 12345
