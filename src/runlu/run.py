"""One training run: train, answer dev and test, write a results row and the answers.

python -m runlu.run --config configs/xlm-r-base.yaml --fraction 0.1 --seed 0
"""

import argparse
import datetime
import gzip
import io
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import yaml

from runlu import data
from runlu.data import Slot
from runlu.machine import describe, environment
from runlu.scoring import drop_ungrounded, score
from runlu.textform import Parse, parse_answer

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
SWEEPS = ROOT / "results" / "sweeps"
LENGTHS = ROOT / "results" / "lengths"
SERVER_TRAINING = ROOT / "results" / "server" / "training"
PREDICTIONS = ROOT / "results" / "predictions"
MODELS = Path(os.environ.get("RUNLU_MODELS", ROOT / "models"))


def run_name(model: str, fraction: float, seed: int) -> str:
    return f"{model}-p{round(fraction * 100)}-s{seed}"


def epochs_for(cfg: dict, fraction: float) -> int:
    return {float(k): v for k, v in cfg["epochs"].items()}[fraction]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.rstrip()


def current_commit(allow_dirty: bool) -> str:
    """The commit that makes this run repeatable; refuse code that is in no commit."""
    dirty = _git("status", "--porcelain", "--", "src", "configs")
    if dirty and not allow_dirty:
        raise SystemExit(f"commit src/ and configs/ first, or pass --allow-dirty:\n{dirty}")
    return _git("rev-parse", "--short=12", "HEAD") + ("-dirty" if dirty else "")


def machine() -> str:
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        return f"{chip}, {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') >> 30} GB"
    return describe(environment())


def base_row(
    cfg: dict, fraction: float, seed: int, train_size: int, device: str, commit: str
) -> dict:
    row = {
        "run": run_name(cfg["name"], fraction, seed),
        "name": cfg["name"],
        "kind": cfg["kind"],
        "model": cfg.get("model", cfg["name"]),
        "revision": cfg.get("revision", "none"),
        "seed": seed,
        "train_fraction": fraction,
        "train_size": train_size,
        "commit": commit,
        "device": device,
        "machine": machine(),
        "date": datetime.date.today().isoformat(),
    }
    if platform.system() == "Linux":  # a rented machine: nobody can look at it again
        row["environment"] = environment()
    return row


def write_predictions(path: Path, ids, parses, raw=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    for i, (uid, parse) in enumerate(zip(ids, parses, strict=True)):
        row = {"id": uid, "intent": parse.intent, "slots": [[s.type, s.value] for s in parse.slots]}
        if raw is not None:
            row["raw"] = raw[i]
        buffer.write(json.dumps(row, ensure_ascii=False) + "\n")
    path.write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))


def read_predictions(path: Path) -> dict[str, Parse]:
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()]
    return {r["id"]: Parse(r["intent"], tuple(Slot(*s) for s in r["slots"])) for r in rows}


def score_part(part, parses) -> dict:
    return score([u.text for u in part], [Parse(u.intent, u.slots) for u in part], parses)


def _run_tfidf(cfg, train_set, parts, seed, **_):
    from runlu import tfidf

    started = time.perf_counter()
    model = tfidf.train(train_set, cfg, seed)
    info = {"train_seconds": time.perf_counter() - started}
    return info, {k: (tfidf.predict(model, [u.text for u in p]), None) for k, p in parts.items()}


def _run_encoder(cfg, train_set, parts, seed, device, epochs, folder):
    from runlu import encoder

    tokenizer, model, maps = encoder.prepare(cfg, train_set, seed, device)
    info = encoder.train(model, tokenizer, train_set, maps, cfg, epochs, seed, device)
    info["weights_sha256"] = data.sha256(encoder.save(model, tokenizer, maps, cfg, folder))
    return info, {
        k: (encoder.predict(model, tokenizer, [u.words for u in p], maps, device), None)
        for k, p in parts.items()
    }


def _run_lora(cfg, train_set, parts, seed, device, epochs, folder):
    import torch

    from runlu import lora
    from runlu.device import seed_everything

    seed_everything(seed)
    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    tokenizer, base = lora.load_base(cfg["model"], cfg["revision"], device, dtype)
    model = lora.add_lora(base, cfg)
    info = lora.train(model, tokenizer, train_set, cfg, epochs, seed, device)
    model.save_pretrained(folder)
    info["weights_sha256"] = data.sha256(folder / "adapter_model.safetensors")
    answers = {}
    for k, p in parts.items():
        started = time.perf_counter()
        raw = lora.generate(model, tokenizer, [u.text for u in p], device)
        info[f"{k}_seconds"] = time.perf_counter() - started
        answers[k] = ([parse_answer(r) for r in raw], raw)
    return info, answers


def settings(cfg: dict) -> dict:
    """What a row was trained with, except the table of epochs: a row keeps its own number."""
    # Through JSON, because a row has been through it.
    return json.loads(json.dumps({k: v for k, v in cfg.items() if k != "epochs"}))


def already_done(path: Path, cfg: dict, epochs: int | None) -> bool:
    """True if this very run has a row; a row made with other settings stops the run."""
    if not path.exists():
        return False
    row = json.loads(path.read_text())
    if settings(row["config"]) != settings(cfg) or row["epochs"] != epochs:
        raise SystemExit(f"{path} was made with other settings; remove it to train again")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="override the config")
    parser.add_argument("--device")
    parser.add_argument("--parts", default="dev,test")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--no-write", action="store_true", help="print the scores only")
    parser.add_argument("--sweep-lr", type=float, help="tuning run: this rate, scored on dev only")
    parser.add_argument("--sweep-epochs", type=int, help="tuning run: this length, dev only")
    parser.add_argument(
        "--server",
        action="store_true",
        help="train a measured model again for the server table: dev only, a row of its own",
    )
    parser.add_argument("--dtype", help="override the config, e.g. float16 on a card without bf16")
    parser.add_argument("--keep-weights", action="store_true", help="keep them below 100% too")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.dtype:
        cfg["dtype"] = args.dtype
    name = run_name(cfg["name"], args.fraction, args.seed)
    rows, keep_answers = RUNS, not args.no_write
    if args.sweep_lr:
        cfg["lr"], args.parts = args.sweep_lr, "dev"
        name, rows, keep_answers = f"{name}-lr{args.sweep_lr:g}", SWEEPS, False
    if args.sweep_epochs:
        args.epochs, args.parts = args.sweep_epochs, "dev"
        name, rows, keep_answers = f"{name}-ep{args.sweep_epochs}", LENGTHS, False
    if args.server:
        args.parts, rows, keep_answers = "dev", SERVER_TRAINING, False
    epochs = None if cfg["kind"] == "tfidf" else args.epochs or epochs_for(cfg, args.fraction)
    if not args.no_write and already_done(rows / f"{name}.json", cfg, epochs):
        print(f"{name}: already done")
        return
    commit = current_commit(args.allow_dirty or args.no_write)
    started = time.perf_counter()
    splits = data.load_splits()
    train_set = data.stratified_subset(splits["train"], args.fraction)
    parts = {k: splits[k] for k in args.parts.split(",")}

    folder = MODELS / (f"tmp-{name}" if args.no_write else name)
    if cfg["kind"] == "tfidf":
        device = "cpu"
        info, answers = _run_tfidf(cfg, train_set, parts, args.seed)
    else:
        from runlu.device import pick_device

        device = pick_device(args.device)
        runner = _run_encoder if cfg["kind"] == "encoder" else _run_lora
        info, answers = runner(
            cfg, train_set, parts, args.seed, device=device, epochs=epochs, folder=folder
        )

    row = base_row(cfg, args.fraction, args.seed, len(train_set), str(device), commit)
    row |= {"run": name, "epochs": epochs, "config": cfg, **info}
    types = {s.type for u in splits["train"] for s in u.slots}
    for k, (parses, raw) in answers.items():
        row[k] = score_part(parts[k], parses)
        if cfg["kind"] == "lora":
            checked = [
                drop_ungrounded(u.text, p, types) for u, p in zip(parts[k], parses, strict=True)
            ]
            row[f"{k}_validated"] = score_part(parts[k], checked)
        if keep_answers:
            write_predictions(
                PREDICTIONS / f"{name}-{k}.jsonl.gz", [u.id for u in parts[k]], parses, raw
            )
    row["wall_seconds"] = time.perf_counter() - started
    if not args.no_write:
        rows.mkdir(parents=True, exist_ok=True)
        (rows / f"{name}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    if folder.exists():  # lets the engines and exports know what these weights are
        source = {k: row[k] for k in ("run", "seed", "train_fraction", "train_size", "config")}
        (folder / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2))
    if folder.exists() and not args.keep_weights and (args.no_write or args.fraction < 1.0):
        for f in folder.iterdir():  # only files this run wrote
            f.unlink()
        folder.rmdir()
    for k in parts:
        s = row[k]
        print(
            f"{name} {k}: intent {s['intent_accuracy']:.4f}  slot F1 {s['slot_f1']:.4f}  "
            f"exact {s['exact_match']:.4f}  invented {s['invented_slots']}"
        )


if __name__ == "__main__":
    main()
