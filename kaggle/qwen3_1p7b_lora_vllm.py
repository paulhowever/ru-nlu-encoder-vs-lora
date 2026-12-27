"""Second stage, on a Kaggle T4: Qwen3-1.7B + LoRA with 3 seeds, then vLLM on CUDA.

NOT RUN, and replaced by gpu/t4.py. No number in this repository comes from this script.

How to run: a notebook with a T4 and internet on, this file as the only cell. The repository
must be readable from there (public, or attached as a dataset and named in RUNLU_SOURCE).
The rows it writes have the schema of the rows made on the Mac: copy /kaggle/working/out/results
over results/ and run `python -m runlu.summary`.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = os.environ.get("RUNLU_SOURCE", "https://github.com/paulhowever/ru-nlu-encoder-vs-lora")
WORK = Path("/kaggle/working/ru-nlu-encoder-vs-lora")
OUT = Path("/kaggle/working/out")
NAME = "qwen3-1.7b-lora"
SEEDS = (0, 1, 2)


def sh(*command: str) -> None:
    print("+", *command, flush=True)
    subprocess.run(command, check=True, cwd=WORK if WORK.exists() else None)


def main() -> None:
    sh("git", "clone", "--depth", "1", SOURCE, str(WORK))
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", str(WORK))
    for seed in SEEDS:
        sh(
            sys.executable,
            "-m",
            "runlu.run",
            "--config",
            f"configs/{NAME}.yaml",
            "--fraction",
            "1.0",
            "--seed",
            str(seed),
        )
    # vLLM goes in last: it pins its own torch, and training must not depend on that version.
    sh(sys.executable, "-m", "runlu.export", "merge", f"models/{NAME}-p100-s0", "models/merged")
    sh(sys.executable, "-m", "pip", "install", "-q", "vllm")
    sh(
        sys.executable,
        "-m",
        "runlu.bench",
        "--engine",
        "lora-vllm",
        "--folder",
        "models/merged",
        "--name",
        f"{NAME}-vllm-t4",
        "--device",
        "cuda",
    )
    # Results only: weights stay behind, publishing them is a separate decision.
    shutil.copytree(WORK / "results", OUT / "results", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
