"""Build results/results.json from the run rows and the saved answers.

    python -m runlu.summary

Scores are recomputed here from the answers in results/predictions; the rows written by the
training runs must agree with them, otherwise the build stops.
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from runlu import data, errors
from runlu.run import (
    LENGTHS,
    PREDICTIONS,
    ROOT,
    RUNS,
    SERVER_TRAINING,
    SWEEPS,
    read_predictions,
    score_part,
    settings,
)
from runlu.scoring import (
    METRICS,
    bootstrap_interval,
    drop_ungrounded,
    paired_bootstrap,
    utterance_counts,
)
from runlu.textform import Parse
from runlu.zeroshot import fixed_sample

BENCH = ROOT / "results" / "bench"
SERVER = ROOT / "results" / "server"
RESULTS = ROOT / "results" / "results.json"
LORA = "qwen3-0.6b-lora"
LARGER = "qwen3-1.7b-lora"
TIMED = {  # the fastest engine of each model
    "rubert-tiny2": "rubert-tiny2-onnx-int8-cpu",
    "rubert-base": "rubert-base-onnx-int8-cpu",
    "xlm-r-base": "xlm-r-base-onnx-int8-cpu",
    LORA: f"{LORA}-mlx-4bit",
}
ENCODERS = ("xlm-r-base", "rubert-base", "rubert-tiny2")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def _counts(part, parses) -> list:
    return [
        utterance_counts(u.text, Parse(u.intent, u.slots), p)
        for u, p in zip(part, parses, strict=True)
    ]


def _quality(part, seeds: list[list[Parse]]) -> dict:
    scores = [score_part(part, parses) for parses in seeds]
    counts = [_counts(part, parses) for parses in seeds]
    block = {"seeds": len(seeds)}
    for metric in METRICS:
        values = [s[metric] for s in scores]
        low, high = bootstrap_interval(counts, metric)
        block[metric] = {
            "mean": mean(values),
            "low": low,
            "high": high,
            "by_seed": values,
            "seed_sd": stdev(values) if len(values) > 1 else None,
        }
    for key in ("predicted_slots", "invented_slots", "not_a_substring"):
        block[key] = sum(s[key] for s in scores)
    block["invented_share"] = (
        block["invented_slots"] / block["predicted_slots"] if block["predicted_slots"] else 0.0
    )
    return block


def _share(fraction: float) -> str:
    return f"p{round(fraction * 100)}"


def check_same_settings(rows: list[dict]) -> None:
    """Seeds are averaged only when nothing but the seed differs."""
    for row in rows[1:]:
        if settings(row["config"]) != settings(rows[0]["config"]):
            raise SystemExit(f"{row['run']} and {rows[0]['run']} differ in config")
        for key in ("epochs", "train_size"):
            if row[key] != rows[0][key]:
                raise SystemExit(f"{row['run']} and {rows[0]['run']} differ in {key}")


def build() -> dict:
    splits = data.load_splits()
    test = splits["test"]
    types = {s.type for u in splits["train"] for s in u.slots}
    train_texts = {u.text for u in splits["train"]}
    fresh = [i for i, u in enumerate(test) if u.text not in train_texts]

    rows = _rows(RUNS)
    answers: dict[tuple[str, str], list[list[Parse]]] = defaultdict(list)
    zero_shot = None
    groups = defaultdict(list)
    for row in rows:
        groups[row["name"], row["train_fraction"]].append(row)
    for group in groups.values():
        check_same_settings(group)
    for row in sorted(rows, key=lambda r: (r["name"], r["train_fraction"], r["seed"])):
        if row["kind"] == "zero-shot":
            zero_shot = row
            continue
        saved = read_predictions(PREDICTIONS / f"{row['run']}-test.jsonl.gz")
        parses = [saved[u.id] for u in test]
        if score_part(test, parses) != row["test"]:
            raise SystemExit(f"{row['run']}: the row does not match its saved answers")
        share = _share(row["train_fraction"])
        answers[row["name"], share].append(parses)
        if row["kind"] == "lora":
            answers[f"{row['name']}-validated", share].append(
                [drop_ungrounded(u.text, p, types) for u, p in zip(test, parses, strict=True)]
            )

    quality: dict[str, dict] = defaultdict(dict)
    for (name, share), seeds in answers.items():
        quality[name][share] = _quality(test, seeds)
        if share == "p100":
            quality[name]["p100_unseen_texts"] = _quality(
                [test[i] for i in fresh], [[p[i] for i in fresh] for p in seeds]
            )

    results = {
        "about": "Built by `python -m runlu.summary` from results/runs, results/bench and "
        "results/predictions. Do not edit by hand.",
        "data": {
            "sha256": data.ARCHIVE_SHA256,
            "train": len(splits["train"]),
            "dev": len(splits["dev"]),
            "test": len(test),
            "test_texts_seen_in_train": len(test) - len(fresh),
            "intents": len({u.intent for u in splits["train"]}),
            "slot_types": 55,
            "gold_test_slots": sum(len(u.slots) for u in test),
            "subset_sizes": {
                _share(f): len(data.stratified_subset(splits["train"], f))
                for f in (0.01, 0.1, 0.3, 1.0)
            },
            "subset_intents": {
                _share(f): len({u.intent for u in data.stratified_subset(splits["train"], f)})
                for f in (0.01, 0.1, 0.3, 1.0)
            },
        },
        "reference": json.loads((ROOT / "results" / "reference.json").read_text()),
        "gate": json.loads((ROOT / "results" / "probe.json").read_text()),
        "quality": quality,
        "comparisons": _comparisons(test, answers),
    }
    if zero_shot:
        results["zero_shot_sample"] = _sample_block(test, answers, zero_shot, types)
    if errors.LABELS.exists():
        results["errors"] = errors.counts_or_saved(json.loads(errors.LABELS.read_text()))
    bench = {r["bench"]: r for r in _rows(BENCH)}
    results["cost"] = {k: _cost(r) for k, r in bench.items()}
    if set(TIMED.values()) | {f"{LORA}-mps"} <= set(bench):
        results["engine_comparisons"] = _engine_comparisons(test)
    served = [r for r in _rows(SERVER) if "bench" in r]  # not probe.json
    if served:
        results["server"] = {r["bench"]: _cost(r) for r in served}
        results["server_training"] = _server_training(rows)
    results["rows"] = rows + list(bench.values())
    results["sweeps"] = [
        {
            "run": r["run"],
            "name": r["name"],
            "lr": r["config"]["lr"],
            "commit": r["commit"],
            "train_size": r["train_size"],
            "seed": r["seed"],
            "epochs": r["epochs"],
            **{f"dev_{m}": r["dev"][m] for m in METRICS},
        }
        for r in _rows(SWEEPS) + _rows(LENGTHS)
    ]
    return results


def _cost(row: dict) -> dict:
    return {f: v for f, v in row.items() if f not in ("config", "test")} | {
        m: row["test"][m] for m in METRICS
    }


def _server_training(rows) -> dict:
    """The models trained again for the server, next to the same run on the laptop: dev only."""
    first = {r["run"]: r for r in rows}
    return {
        r["name"]: {
            "run": r["run"],
            "commit": r["commit"],
            "date": r["date"],
            "dtype": r["config"].get("dtype", "float32"),
            "train_seconds": r["train_seconds"],
            "weights_sha256": r["weights_sha256"],
            **{f"dev_{m}": r["dev"][m] for m in METRICS},
            **{f"laptop_dev_{m}": first[r["run"]]["dev"][m] for m in METRICS},
        }
        for r in _rows(SERVER_TRAINING)
    }


def _comparisons(test, answers) -> dict:
    """Paired differences: each encoder minus Qwen with LoRA, at every share both have."""
    out: dict[str, dict] = defaultdict(dict)
    pairs = [(e, f"{LORA}-validated") for e in ENCODERS]
    pairs += [("xlm-r-base", "rubert-base"), ("rubert-base", "rubert-tiny2")]
    pairs += [(f"{LORA}-validated", LORA)]
    pairs += [(e, f"{LARGER}-validated") for e in ENCODERS]
    pairs += [(f"{LARGER}-validated", f"{LORA}-validated"), (f"{LARGER}-validated", LARGER)]
    for a, b in pairs:
        for share in ("p1", "p10", "p30", "p100"):
            if answers.get((a, share)) and answers.get((b, share)):
                left = [_counts(test, p) for p in answers[a, share]]
                right = [_counts(test, p) for p in answers[b, share]]
                out[f"{a}_minus_{b}"][share] = {
                    m: paired_bootstrap(left, right, m) for m in METRICS
                }
    return out


def _engine_comparisons(test) -> dict:
    """The answers given while the engines were timed, seed 0: smaller weights cost accuracy."""
    timed = [(TIMED[e], TIMED[LORA]) for e in ENCODERS]
    out = {}
    for a, b in [*timed, (f"{LORA}-mps", TIMED[LORA])]:
        left, right = (
            _counts(test, [saved[u.id] for u in test])
            for saved in (read_predictions(PREDICTIONS / f"bench-{n}.jsonl.gz") for n in (a, b))
        )
        out[f"{a}_minus_{b}"] = {m: paired_bootstrap([left], [right], m) for m in METRICS}
    return out


def _sample_block(test, answers, row, types) -> dict:
    """Every full-data model on the same utterances the zero-shot model saw."""
    sample = fixed_sample(test, row["config"]["sample"])
    index = {u.id: i for i, u in enumerate(test)}
    saved = read_predictions(PREDICTIONS / f"{row['run']}-test_sample.jsonl.gz")
    raw = [saved[u.id] for u in sample]
    checked = [drop_ungrounded(u.text, p, types) for u, p in zip(sample, raw, strict=True)]
    block = {
        "size": len(sample),
        "gold_slots": sum(len(u.slots) for u in sample),
        row["name"]: _quality(sample, [raw]),
        f"{row['name']}-validated": _quality(sample, [checked]),
    }
    for (name, share), seeds in answers.items():
        if share == "p100":
            block[name] = _quality(sample, [[p[index[u.id]] for u in sample] for p in seeds])
    return block


def main() -> None:
    results = build()
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")
    for name, shares in sorted(results["quality"].items()):
        for share, q in shares.items():
            print(
                f"{name:28s} {share:18s} seeds {q['seeds']}  "
                + "  ".join(
                    f"{m} {q[m]['mean'] * 100:5.1f} [{q[m]['low'] * 100:.1f}, "
                    f"{q[m]['high'] * 100:.1f}]"
                    for m in METRICS
                )
                + f"  invented {q['invented_slots']}/{q['predicted_slots']}"
            )


if __name__ == "__main__":
    main()
