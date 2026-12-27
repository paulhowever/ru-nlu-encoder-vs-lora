"""The Colab notebook: what it carries, what it chooses by itself and in which order it works."""

import base64
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "gpu" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t4, build = _load("t4"), _load("build")


def test_every_cell_of_the_notebook_is_python_and_carries_the_commits():
    book = build.notebook(build.script(b"bundle", "a" * 40))
    cells = ["".join(c["source"]) for c in book["cells"]]
    for cell in cells:
        compile(cell, "cell", "exec")
    assert base64.b64encode(b"bundle").decode() in cells[0] and "a" * 40 in cells[0]
    assert "drive.google" not in json.dumps(book) and "@" not in cells[0]


def test_the_choice_goes_into_the_config_and_nothing_else_changes():
    text = (ROOT / "configs/qwen3-1.7b-lora.yaml").read_text()
    before = yaml.safe_load(text)
    after = yaml.safe_load(t4.with_choice(text, lr=2e-4, epochs=40))
    assert after["lr"] == 2e-4 and after["epochs"][0.01] == 40
    assert {k: v for k, v in after.items() if k not in ("lr", "epochs")} == {
        k: v for k, v in before.items() if k not in ("lr", "epochs")
    }
    assert {k: v for k, v in after["epochs"].items() if k != 0.01} == {
        k: v for k, v in before["epochs"].items() if k != 0.01
    }


def test_the_best_value_is_the_best_on_dev_and_a_tie_goes_to_the_smaller():
    assert t4.best({1e-4: 0.5, 5e-4: 0.6, 1e-3: 0.6}) == 5e-4


def test_the_full_set_comes_before_the_small_ones_and_30_percent_is_last():
    assert t4.TRAINING[:3] == [(1.0, 0), (1.0, 1), (1.0, 2)]
    assert {f for f, _ in t4.TRAINING[3:9]} == {0.1, 0.01}
    assert t4.LAST == [(0.3, 0), (0.3, 1), (0.3, 2)]


def test_a_step_that_does_not_fit_into_the_time_left_is_not_started(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(t4, "seconds_left", lambda: 100)
    monkeypatch.setattr(t4, "logged", lambda log, *c, **k: ran.append(log) or True)
    assert not t4.step("long", tmp_path / "a", 101, "x") and ran == []
    assert t4.step("short", tmp_path / "a", 99, "x") and ran == ["short"]
    (tmp_path / "b").touch()
    assert t4.step("done", tmp_path / "b", 99, "x") and ran == ["short"]


@pytest.mark.skipif(
    subprocess.run(["git", "cat-file", "-e", build.PUBLISHED], cwd=ROOT).returncode != 0,
    reason="a shallow clone has no such commit",
)
def test_the_bundle_leads_from_the_published_commit_to_this_one(tmp_path):
    data, head = build.commits()
    if not data:
        pytest.skip("nothing is ahead of the published commit")
    path = tmp_path / "b"
    path.write_bytes(data)
    listed = subprocess.run(
        ["git", "bundle", "list-heads", str(path)], cwd=ROOT, capture_output=True, text=True
    ).stdout
    assert head in listed
