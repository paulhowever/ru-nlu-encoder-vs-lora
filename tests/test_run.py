import json

import pytest

from runlu import run
from runlu.data import Slot, Utterance
from runlu.textform import Parse


def test_run_name_is_stable():
    assert run.run_name("xlm-r-base", 0.01, 2) == "xlm-r-base-p1-s2"
    assert run.run_name("xlm-r-base", 1.0, 0) == "xlm-r-base-p100-s0"


def test_predictions_survive_the_file(tmp_path):
    parses = [Parse("alarm_set", (Slot("time", "пять утра"),)), Parse("", ())]
    path = tmp_path / "p.jsonl.gz"
    run.write_predictions(path, ["7", "9"], parses, raw=["alarm_set | time: пять утра", ""])
    assert run.read_predictions(path) == {"7": parses[0], "9": parses[1]}


def test_same_predictions_give_the_same_bytes(tmp_path):
    for name in ("a", "b"):
        run.write_predictions(tmp_path / f"{name}.jsonl.gz", ["1"], [Parse("x", ())])
    assert (tmp_path / "a.jsonl.gz").read_bytes() == (tmp_path / "b.jsonl.gz").read_bytes()


def test_a_dirty_tree_is_refused(monkeypatch):
    monkeypatch.setattr(
        run, "_git", lambda *a: " M src/runlu/run.py" if a[0] == "status" else "abc"
    )
    with pytest.raises(SystemExit):
        run.current_commit(allow_dirty=False)
    assert run.current_commit(allow_dirty=True) == "abc-dirty"


def test_epochs_are_read_by_share():
    cfg = {"epochs": {0.01: 60, 1.0: 10}}
    assert run.epochs_for(cfg, 1.0) == 10 and run.epochs_for(cfg, 0.01) == 60


def test_tfidf_learns_a_separable_toy_set():
    from runlu import tfidf

    def u(i, text, intent):
        return Utterance(str(i), text, intent, tuple(text.split()), (), ())

    train = [
        u(0, "включи свет", "light"),
        u(1, "включи лампу", "light"),
        u(2, "какая погода", "weather"),
        u(3, "погода завтра", "weather"),
    ]
    cfg = {"word_ngrams": [1, 1], "char_ngrams": [2, 3], "alpha": 0.1}
    model = tfidf.train(train, cfg, seed=0)
    assert tfidf.predict(model, ["погода сегодня"]) == [Parse("weather", ())]


def test_row_has_what_the_brief_asks_for():
    row = run.base_row(
        {"name": "m", "model": "org/m", "revision": "r", "kind": "encoder"},
        0.1,
        1,
        1151,
        "cpu",
        "abc",
    )
    for key in ("model", "seed", "train_size", "commit", "device", "date", "machine"):
        assert row[key] not in (None, ""), key
    json.dumps(row)


def test_a_row_made_with_other_settings_is_not_reused(tmp_path):
    path = tmp_path / "m-p100-s0.json"
    cfg = {"name": "m", "lr": 1e-4}
    assert run.already_done(path, cfg, 3) is False
    path.write_text(json.dumps({"config": cfg, "epochs": 3, "commit": "abc"}))
    assert run.already_done(path, cfg, 3) is True
    for other, epochs in (({"name": "m", "lr": 2e-4}, 3), (cfg, 1)):
        with pytest.raises(SystemExit):
            run.already_done(path, other, epochs)


def test_seeds_with_different_settings_are_not_averaged():
    from runlu.summary import check_same_settings

    row = {"run": "a", "config": {"lr": 1}, "epochs": 3, "train_size": 5}
    check_same_settings([row, dict(row, run="b")])
    with pytest.raises(SystemExit):
        check_same_settings([row, dict(row, run="b", epochs=1)])
