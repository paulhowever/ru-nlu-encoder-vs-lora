"""Qwen3-1.7B + LoRA and the server latency table on one NVIDIA T4, in Google Colab.

NOT RUN YET on a card: rehearsed on stand-in results only.

    python t4.py trial   # install, time a few training steps, take one model as far as vLLM
    python t4.py run     # everything else, in the order of what must not be lost
    python t4.py pack    # the results so far, at any moment

`gpu/build.py` puts this file into a notebook together with the commits. Every step leaves a
file and is skipped if the file is there, so a lost machine costs one step, not the run. A step
that does not fit into the time left is not started.
"""

import base64
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BUNDLE = ""
HEAD = ""

SOURCE = "https://github.com/paulhowever/ru-nlu-encoder-vs-lora"
BASE = Path(os.environ.get("RUNLU_BASE", "/content/nlu"))
REPO = BASE / "repo"
VLLM = BASE / "vllm"
VLLM_VERSION = "0.35.0"  # built for CUDA 13, needs a driver of the 580 series
BUDGET_S = 8 * 3600
BIG, SMALL = "qwen3-1.7b-lora", "qwen3-0.6b-lora"
ENCODERS = ("rubert-tiny2", "rubert-base", "xlm-r-base")
TRAINING = [(f, s) for f in (1.0, 0.1, 0.01) for s in (0, 1, 2)]
LAST = [(0.3, s) for s in (0, 1, 2)]
EPOCHS = {0.01: 20, 0.1: 8, 0.3: 5, 1.0: 3}
STEPS = {0.01: 8, 0.1: 72, 0.3: 216, 1.0: 720}  # in one epoch, batches of 16
ANSWER_S = 420  # loading the model and answering dev and test
IDENTITY = {
    f"GIT_{who}_{what}": value
    for who in ("AUTHOR", "COMMITTER")
    for what, value in (
        ("NAME", "paulhowever"),
        ("EMAIL", "paulhowever" + chr(64) + "users.noreply.github.com"),
    )
}


def sh(*command, **kwargs) -> None:
    print("+", *command, flush=True)
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def seconds_left() -> float:
    return BUDGET_S - (time.time() - float((BASE / "started").read_text()))


def logged(log: str, *command, env: dict | None = None) -> bool:
    """Run one step with its output in results/logs; True if it ended well."""
    path = REPO / "results" / "logs" / f"{log}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with path.open("w") as out:
        code = subprocess.run(
            [str(c) for c in command],
            cwd=REPO,
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})},
        ).returncode
    tail = path.read_text(errors="replace").strip().splitlines()[-(2 if code == 0 else 25) :]
    left = f"{time.time() - started:.0f} s, {seconds_left() / 3600:.1f} h left"
    print(f"[{time.strftime('%H:%M:%S')}] {'ok' if code == 0 else 'FAILED'} {log}: {left}")
    print("   ", "\n    ".join(tail), flush=True)
    return code == 0


def step(log: str, done: Path, needs_s: float, *command, env: dict | None = None) -> bool:
    if done.exists():
        return True
    if needs_s > seconds_left():
        print(f"NOT STARTED {log}: needs {needs_s:.0f} s, {seconds_left():.0f} s left", flush=True)
        return False
    return logged(log, *command, env=env)


def uv(*args) -> list:
    return [sys.executable, "-m", "uv", *args]


def python(*args) -> list:
    return [REPO / ".venv/bin/python", "-m", *args]


def setup() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    if not (BASE / "started").exists():
        (BASE / "started").write_text(str(time.time()))
    sh("nvidia-smi")
    if not REPO.exists():
        sh("git", "clone", "--quiet", SOURCE, REPO)
    if BUNDLE:
        (BASE / "commits.bundle").write_bytes(base64.b64decode(BUNDLE))
        sh("git", "fetch", "--quiet", BASE / "commits.bundle", "HEAD", cwd=REPO)
    if subprocess.run(["git", "merge-base", "--is-ancestor", HEAD, "HEAD"], cwd=REPO).returncode:
        sh("git", "merge", "--quiet", "--ff-only", HEAD, cwd=REPO)
    sh(sys.executable, "-m", "pip", "install", "--quiet", "uv==0.12.17")
    sh(*uv("sync", "--quiet", "--frozen", "--no-dev", "--extra", "onnx"), cwd=REPO)
    if not VLLM.exists():
        sh(*uv("venv", "--quiet", "--python", "3.12", VLLM))
    sh(*uv("pip", "install", "--quiet", "--python", VLLM, f"vllm=={VLLM_VERSION}"))
    folder = REPO / "results" / "server"
    folder.mkdir(parents=True, exist_ok=True)
    for name, place in (("training", REPO / ".venv"), ("vllm", VLLM)):
        with (folder / f"packages-{name}.txt").open("w") as out:
            sh(*uv("pip", "freeze", "--exclude-editable", "--python", place), stdout=out)
    sh(*python("runlu.data"), cwd=REPO)


def trial() -> None:
    setup()
    for dtype in ("float16", "float32"):
        logged(
            f"probe-{BIG}-t4-{dtype}",
            *python("runlu.probe", "--config", f"configs/{BIG}.yaml", "--steps", 40),
            *("--dtype", dtype, "--out", "results/server/probe.json"),
        )
    serve_again([SMALL])
    server([SMALL])
    (REPO / "results/server" / f"{SMALL}-t4-vllm.json").unlink(missing_ok=True)  # only a trial
    print("END OF TRIAL", flush=True)


def step_seconds() -> float:
    import json

    rows = json.loads((REPO / "results/server/probe.json").read_text())
    return next(r["mean_step_seconds"] for r in rows if r["dtype"] == "float16")


def train(config: str, fraction: float, seed: int, *extra, folder="runs", needs_s=None) -> bool:
    name = f"{config}-p{round(fraction * 100)}-s{seed}"
    if needs_s is None:
        epochs = chosen_epochs() if fraction == 0.01 else EPOCHS[fraction]
        needs_s = STEPS[fraction] * epochs * step_seconds() * 1.15 + ANSWER_S
    return step(
        f"{config}-{fraction}-s{seed}" + ("-server" if "--server" in extra else ""),
        REPO / "results" / folder / f"{name}.json",
        needs_s,
        *python("runlu.run", "--config", f"configs/{config}.yaml", "--fraction", fraction),
        *("--seed", seed, *extra),
    )


def best(scores: dict) -> float:
    """The best on dev; a tie goes to the smaller value, as in runlu.next_rate."""
    return max(sorted(scores), key=scores.get)


def with_choice(text: str, lr: float, epochs: int) -> str:
    text, a = re.subn(r"^lr: .*$", f"lr: {lr:.1e}  # the best on dev", text, flags=re.M)
    text, b = re.subn(
        r"^epochs: \{0\.01: \d+(.*\}).*$",
        rf"epochs: {{0.01: {epochs}\1  # 1%: the best on dev",
        text,
        flags=re.M,
    )
    assert a == b == 1
    return text


def scores(folder: str, fraction: float, key) -> dict:
    import json

    rows = [json.loads(p.read_text()) for p in (REPO / "results" / folder).glob(f"{BIG}-*.json")]
    return {key(r): r["dev"]["exact_match"] for r in rows if r["train_fraction"] == fraction}


def chosen_epochs() -> int:
    text = (REPO / "configs" / f"{BIG}.yaml").read_text()
    return int(re.search(r"^epochs: \{0\.01: (\d+)", text, flags=re.M).group(1))


def next_value(*args) -> str:
    command = [str(c) for c in python("runlu.next_rate", BIG, *args)]
    return subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def tune() -> None:
    """The rule of scripts/sweep.sh: a few values, then more beyond the edge where the best sits."""
    marker = BASE / "tuned"
    if marker.exists():
        return
    config = REPO / "configs" / f"{BIG}.yaml"

    def rate(value) -> None:
        name = f"{BIG}-p10-s0-lr{float(value):g}.json"
        command = python("runlu.run", "--config", config, "--fraction", 0.1, "--sweep-lr", value)
        step(f"sweep-{BIG}-lr{value}", REPO / "results/sweeps" / name, 1200, *command)

    for value in ("1e-4", "2e-4", "5e-4"):
        rate(value)
    for _ in range(4):
        if not (value := next_value()):
            break
        rate(value)
    lr = best(scores("sweeps", 0.1, lambda r: r["config"]["lr"]))
    config.write_text(with_choice(config.read_text(), lr, chosen_epochs()))
    commit("configs: the learning rate of Qwen3-1.7B, chosen on dev")

    def length(value) -> None:
        name = f"{BIG}-p1-s0-ep{value}.json"
        command = python("runlu.run", "--config", config, "--fraction", 0.01)
        command += ["--sweep-epochs", value]
        step(f"length-{BIG}-0.01-ep{value}", REPO / "results/lengths" / name, 900, *command)

    for value in (20, 40, 80):
        length(value)
    for _ in range(2):
        if not (value := next_value("--epochs", 0.01)):
            break
        length(value)
    epochs = best(scores("lengths", 0.01, lambda r: r["epochs"]))
    config.write_text(with_choice(config.read_text(), lr, epochs))
    commit("configs: the length of training of Qwen3-1.7B on 1%, chosen on dev")
    marker.touch()


def commit(message: str) -> None:
    """Rows name a commit, so the choice is committed here; the archive carries the commit home."""
    env = {**os.environ, **IDENTITY}
    if subprocess.run(["git", "diff", "--quiet", "--", "configs"], cwd=REPO).returncode:
        sh("git", "commit", "--quiet", "-m", message, "--", "configs", cwd=REPO, env=env)


def exports(names) -> None:
    for name in names:
        source = f"models/{name}-p100-s0"
        if name in ENCODERS:
            done, command = "model-int8.onnx", python("runlu.export", "onnx", source)
            step(f"export-{name}", REPO / source / done, 300, *command)
        else:
            out = f"models/{name}-merged"
            command = python("runlu.export", "merge", source, out)
            step(f"export-{name}", REPO / out / "source.json", 400, *command)


def server(names) -> None:
    """One request at a time, every engine alone on the machine, one after another."""
    rows = []
    for name in names:
        if name in ENCODERS:
            folder = f"models/{name}-p100-s0"
            rows += [
                (f"{name}-t4-cuda", "encoder-torch", folder, "cuda"),
                (f"{name}-t4-cpu", "encoder-torch", folder, "cpu"),
                (f"{name}-t4-onnx-int8-cpu", "encoder-onnx-int8", folder, "cpu"),
            ]
        else:
            rows.append((f"{name}-t4-vllm", "lora-vllm", f"models/{name}-merged", "cuda"))
    for name, engine, folder, device in rows:
        interpreter = VLLM / "bin/python" if engine == "lora-vllm" else REPO / ".venv/bin/python"
        step(
            f"bench-{name}",
            REPO / "results/server" / f"{name}.json",
            600,
            *(interpreter, "-m", "runlu.bench", "--name", name, "--engine", engine),
            *("--folder", folder, "--device", device, "--out", "results/server"),
            env={"PYTHONPATH": str(REPO / "src")},
        )


def serve_again(names) -> None:
    """Models measured on the laptop are trained once more: their weights stayed there."""
    for name in names:
        half = ("--dtype", "float16") if name == SMALL else ()
        train(name, 1.0, 0, "--server", *half, folder="server/training", needs_s=2400)
    exports(names)


def run() -> None:
    tune()
    for fraction, seed in TRAINING[:3]:
        train(BIG, fraction, seed)
        pack()
    serve_again(ENCODERS)
    exports([BIG])
    server([*ENCODERS, SMALL, BIG])
    pack()
    for fraction, seed in TRAINING[3:] + LAST:
        train(BIG, fraction, seed)
        pack()
    print("END OF RUN", flush=True)


def pack() -> Path:
    """New files of results/ and the commits made here; no weights."""
    folder = BASE / "pack"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    listed = subprocess.run(
        ["git", "ls-files", "--others", "--modified", "--exclude-standard", "results"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in listed:
        if (REPO / name).exists():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, folder / name)
    shutil.copy(BASE / "run.log", folder / "run.log")
    made = subprocess.run(
        ["git", "rev-list", f"{HEAD}..HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.split()
    if made:
        command = ["git", "bundle", "create", "--quiet", str(folder / "machine.bundle")]
        subprocess.run([*command, f"{HEAD}..HEAD"], cwd=REPO, check=True)
    archive = shutil.make_archive(str(BASE / "ru-nlu-t4"), "zip", folder)
    print(f"packed {len(listed)} files, {len(made)} commits: {os.path.getsize(archive)} bytes")
    return Path(archive)


if __name__ == "__main__":
    {"trial": trial, "run": run, "pack": pack}[sys.argv[1]]()
