"""The first gate: time LoRA steps on real batches and choose how much to train."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import yaml

from runlu import data, lora
from runlu.device import CACHE_LIMIT_GIB, pick_device, seed_everything
from runlu.run import base_row, current_commit


def plan_for(epoch_minutes: float) -> str:
    if epoch_minutes <= 25:
        return "A"
    return "B" if epoch_minutes <= 45 else "cut-down"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qwen3-0.6b-lora.yaml")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--dtype", help="override the config")
    parser.add_argument("--out", default="results/probe.json")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.dtype:
        cfg["dtype"] = args.dtype
    commit = current_commit(allow_dirty=True)
    device = pick_device()
    seed_everything(0)
    tokenizer, base = lora.load_base(
        cfg["model"], cfg["revision"], device, getattr(torch, cfg["dtype"])
    )
    model = lora.add_lora(base, cfg)
    train_set = data.load_splits()["train"]
    load_before = os.getloadavg()[0]
    r = lora.train(model, tokenizer, train_set, cfg, 1, 0, device, max_steps=args.steps)
    # The first steps compile Metal kernels; every new batch shape can, so only 5 are dropped.
    seconds = statistics.mean(r["step_seconds"][5:])
    minutes = seconds * r["steps_per_epoch"] / 60
    row = {
        "model": cfg["model"],
        "dtype": cfg["dtype"],
        "batch_size": cfg["batch_size"],
        "steps": args.steps,
        "mean_step_seconds": round(seconds, 3),
        "median_step_seconds": round(statistics.median(r["step_seconds"][5:]), 3),
        "max_step_seconds": round(max(r["step_seconds"][5:]), 3),
        "steps_per_epoch": r["steps_per_epoch"],
        "cache_limit_gib": CACHE_LIMIT_GIB,
        "mean_loss": round(r["mean_loss"], 4),
        "epoch_minutes": round(minutes, 1),
        "peak_gpu_gib": round(r["peak_gpu_gib"], 2),
        "plan": plan_for(minutes),
        "load_average_before": round(load_before, 2),
    }
    place = base_row(cfg, 1.0, 0, len(train_set), str(device), commit)
    row |= {
        k: place[k] for k in ("commit", "device", "machine", "date", "environment") if k in place
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps([*rows, row], indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
