import json

import pytest

from runlu import data, errors
from runlu.data import Slot
from runlu.textform import Parse

ROWS = [
    {"id": "1", "encoder": "right", "lora": "alarm_set"},
    {"id": "2", "encoder": "alarm_set", "lora": "right"},
    {"id": "3", "encoder": "alarm_set", "lora": "play_music"},
]


def test_slot_order_does_not_make_an_error():
    a, b = Slot("time", "пять"), Slot("date", "завтра")
    assert errors.same(Parse("alarm_set", (a, b)), Parse("alarm_set", (b, a)))
    assert not errors.same(Parse("alarm_set", (a,)), Parse("alarm_set", (a, b)))


def test_counts_refuse_labels_of_another_sample(monkeypatch):
    monkeypatch.setattr(errors, "sample", lambda *_: (ROWS, 40))
    labels = {
        "encoder": "e",
        "lora": "l",
        "meaning": {"gold": "", "model": ""},
        "classes": {"1": "gold", "2": "model", "3": "model"},
    }
    counted = errors.counts(labels)
    assert counted["classes"] == {"gold": 1, "model": 2}
    assert (counted["encoder_only"], counted["lora_only"], counted["both"]) == (1, 1, 1)
    labels["classes"].pop("3")
    with pytest.raises(SystemExit):
        errors.counts(labels)
    labels["counts"] = counted
    assert errors.counts_or_saved(labels) == counted


@pytest.mark.skipif(not data.archive_path().exists(), reason="run `make data` first")
def test_saved_counts_are_the_counts_of_the_labels():
    labels = json.loads(errors.LABELS.read_text())
    try:
        assert errors.counts(labels) == labels["counts"]
    except errors.StaleSample:
        pytest.skip("the models were trained again")
