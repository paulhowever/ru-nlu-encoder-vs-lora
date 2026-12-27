"""results/results.json: complete rows, and scores that follow from the saved answers."""

import json
import re
import subprocess

import pytest

from runlu import data
from runlu.render import RESULTS, ROOT
from runlu.run import PREDICTIONS, read_predictions, score_part

ROWS = json.loads(RESULTS.read_text())["rows"]
T4_RUN = pytest.mark.skipif(
    "server" not in json.loads(RESULTS.read_text()), reason="gpu/t4.py has not been run yet"
)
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


@T4_RUN
def test_the_larger_model_is_measured_with_three_seeds_on_the_full_set():
    quality = json.loads(RESULTS.read_text())["quality"]
    assert quality["qwen3-1.7b-lora"]["p100"]["seeds"] == 3
    assert "p100" in quality["qwen3-1.7b-lora-validated"]


@T4_RUN
def test_every_server_row_names_the_card_the_driver_and_the_versions():
    server = json.loads(RESULTS.read_text())["server"]
    assert {r["name"] for r in server.values()} == {
        "rubert-tiny2",
        "rubert-base",
        "xlm-r-base",
        "qwen3-0.6b-lora",
        "qwen3-1.7b-lora",
    }
    for row in server.values():
        env = row["environment"]
        assert env["gpu"] == "Tesla T4" and env["driver"] and env["cpu"] and row["date"]
        engine = {"lora-vllm": "vllm", "encoder-onnx-int8": "onnxruntime"}
        assert env["versions"][engine.get(row["engine"], "torch")]
        assert row["p50_ms"] <= row["p95_ms"] and row["single_requests"] == 300
    assert len({r["machine"] for r in server.values()}) == 1, "one machine for the whole table"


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
