"""Make the Colab notebook: gpu/t4.py with the commits GitHub does not have yet inside.

    python gpu/build.py      # writes gpu/build/ru-nlu-t4.ipynb; nothing is sent anywhere

The machine clones the public repository and adds these commits, so every row it writes names
a commit of this history.
"""

import base64
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = "f132b5c"
OUT = ROOT / "gpu" / "build" / "ru-nlu-t4.ipynb"

WRITE = """from pathlib import Path

BASE = Path("/content/nlu")
BASE.mkdir(parents=True, exist_ok=True)
SCRIPT = {script!r}
(BASE / "t4.py").write_text(SCRIPT)
print("written:", len(SCRIPT), "characters")
"""
START = """import os
import subprocess
import sys

def start(stage):
    if "process" in globals() and process.poll() is None:
        print("already running, process", process.pid)
        return process
    # These two belong to the Colab kernel; the project has its own environment.
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONPATH")}
    log = open(BASE / "run.log", "ab")
    command = [sys.executable, "-u", str(BASE / "t4.py"), stage]
    print("started:", stage)
    return subprocess.Popen(
        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )

process = start("trial")
"""
FOLLOW = """import time

def follow(minutes=700):
    end = time.time() + 60 * minutes
    with open(BASE / "run.log", errors="replace") as shown:
        while time.time() < end:
            ended = process.poll() is not None  # asked before reading: no last line is lost
            print(shown.read(), end="", flush=True)
            if ended:
                print("exit code", process.returncode)
                return
            time.sleep(2)

follow()
"""


def commits() -> tuple[bytes, str]:
    """The commits after the published one as a git bundle (empty if there are none)."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    if git("rev-parse", PUBLISHED) == head:
        return b"", head
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "commits.bundle"
        git("bundle", "create", str(path), f"{PUBLISHED}..HEAD")
        return path.read_bytes(), head


def script(bundle: bytes, head: str) -> str:
    text = (ROOT / "gpu" / "t4.py").read_text()
    text = text.replace('BUNDLE = ""', f'BUNDLE = "{base64.b64encode(bundle).decode()}"', 1)
    return text.replace('HEAD = ""', f'HEAD = "{head}"', 1)


def notebook(text: str) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": OUT.name, "gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": source.splitlines(keepends=True),
            }
            for source in (WRITE.format(script=text), START, FOLLOW)
        ],
    }


def main() -> None:
    bundle, head = commits()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(notebook(script(bundle, head)), indent=1) + "\n")
    print(f"{OUT.relative_to(ROOT)}: commit {head[:7]}, {len(bundle)} bytes of new commits")


if __name__ == "__main__":
    main()
