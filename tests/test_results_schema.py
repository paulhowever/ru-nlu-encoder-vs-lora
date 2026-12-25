"""results/results.json: complete rows, and scores that follow from the saved answers."""

import json
import re
import subprocess

import pytest

from runlu import data
from runlu.render import RESULTS, ROOT
from runlu.run import PREDICTIONS, read_predictions, score_part

ROWS = json.loads(RESULTS.read_text())["rows"]
REQUIRED = ("model", "seed", "train_size", "commit", "device", "machine", "date", "wall_seconds")


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.get("bench", r["run"]))
def test_every_row_says_what_was_run_where_and_when(row):
    for key in REQUIRED:
        assert row.get(key) not in (None, ""), key
    assert re.fullmatch(r"[0-9a-f]{12}", row["commit"]), "the code of a row must be committed"
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", row["date"])
    assert row["wall_seconds"] > 0


def test_trained_rows_carry_the_hash_of_their_weights():
    for row in ROWS:
        if row["kind"] in ("encoder", "lora") and "bench" not in row:
            assert re.fullmatch(r"[0-9a-f]{64}", row["weights_sha256"]), row["run"]


def test_cost_rows_say_how_busy_the_machine_was():
    cost = [r for r in ROWS if "bench" in r]
    assert cost
    for row in cost:
        assert row["load_average_before"] >= 0 and row["p50_ms"] <= row["p95_ms"], row["bench"]


def test_no_weights_and_no_dataset_in_git():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    assert not re.findall(r".*\.(?:safetensors|bin|gguf|onnx|tar\.gz)$", files, flags=re.M)
    assert "ru-RU.jsonl" not in files


def test_no_home_folder_of_anyone_in_git():
    pattern = "/" + "Users/|/" + "home/[a-z]"
    found = subprocess.run(
        ["git", "grep", "-nIE", pattern], cwd=ROOT, capture_output=True, text=True
    )
    assert found.stdout == ""


@pytest.mark.skipif(not data.archive_path().exists(), reason="run `make data` first")
def test_scores_follow_from_the_saved_answers():
    test = data.load_splits()["test"]
    checked = 0
    for row in ROWS:
        if "bench" in row or row["kind"] == "zero-shot":
            continue
        saved = read_predictions(PREDICTIONS / f"{row['run']}-test.jsonl.gz")
        assert score_part(test, [saved[u.id] for u in test]) == row["test"], row["run"]
        checked += 1
    assert checked
