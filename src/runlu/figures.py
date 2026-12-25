"""Figures for the pages, drawn from results/results.json.

python -m runlu.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from runlu.render import RESULTS, ROOT, show

OUT = ROOT / "docs" / "img"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SHARES = ("p1", "p10", "p30", "p100")
CURVES = (
    ("xlm-r-base", "XLM-R base", BLUE),
    ("qwen3-0.6b-lora-validated", "Qwen3-0.6B + LoRA", ORANGE),
    ("rubert-base", "ruBert-base", AQUA),
    ("rubert-tiny2", "rubert-tiny2", YELLOW),
)
MODELS = {
    "rubert-tiny2": "rubert-tiny2",
    "rubert-base": "ruBert-base",
    "xlm-r-base": "XLM-R base",
    "qwen3-0.6b-lora": "LoRA",
}
ENGINES = {
    "cpu": ("PyTorch", "cpu"),
    "onnx-int8-cpu": ("ONNX int8", "cpu"),
    "mps": ("PyTorch", "gpu"),
    "mlx-4bit": ("MLX 4-bit", "gpu"),
    "vllm": ("vLLM-Metal", "gpu"),
}
WORDS = {
    "en": {
        "curve": "Exact match by the number of labelled commands",
        "labelled": "Labelled training commands (log scale)",
        "exact": "Exact match on test, %",
        "cost": "Time of one request: median and 95th percentile",
        "latency": "Milliseconds (log scale)",
        "cpu": "CPU",
        "gpu": "GPU",
        "encoder": "Encoder",
        "llm": "Qwen3-0.6B + LoRA",
    },
    "ru": {
        "curve": "Точное совпадение и число размеченных команд",
        "labelled": "Размеченных команд в обучении (лог. шкала)",
        "exact": "Точное совпадение на test, %",
        "cost": "Время одного запроса: медиана и 95-й перцентиль",
        "latency": "Миллисекунды (лог. шкала)",
        "cpu": "CPU",
        "gpu": "GPU",
        "encoder": "Энкодер",
        "llm": "Qwen3-0.6B + LoRA",
    },
}


def _axes(title: str, x: str, y: str):
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel(x, color=MUTED, fontsize=10)
    ax.set_ylabel(y, color=MUTED, fontsize=10)
    ax.set_xscale("log")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    return fig, ax


def learning_curve(results: dict, lang: str) -> None:
    words = WORDS[lang]
    fig, ax = _axes(words["curve"], words["labelled"], words["exact"])
    sizes = results["data"]["subset_sizes"]
    for name, label, color in CURVES:
        quality = results["quality"].get(name, {})
        shares = [s for s in SHARES if s in quality]
        x = [sizes[s] for s in shares]
        blocks = [quality[s]["exact_match"] for s in shares]
        y = [b["mean"] * 100 for b in blocks]
        spread = [
            [(b["mean"] - b["low"]) * 100 for b in blocks],
            [(b["high"] - b["mean"]) * 100 for b in blocks],
        ]
        ax.errorbar(
            x,
            y,
            yerr=spread,
            color=color,
            linewidth=2,
            elinewidth=1.2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=label,
        )
    ticks = [sizes[s] for s in SHARES]
    ax.set_xticks(ticks, [show(t, "int", lang == "ru") for t in ticks])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"learning-curve.{lang}.png")
    plt.close(fig)


def cost(results: dict, lang: str) -> None:
    """One line per model and engine: a dot at the median, a bar up to the 95th percentile."""
    words = WORDS[lang]
    fig, ax = _axes(words["cost"], words["latency"], "")
    fig.set_size_inches(8, 5.4)
    rows = sorted(results["cost"].items(), key=lambda item: -item[1]["p50_ms"])
    for kind, color in (("encoder", BLUE), ("lora", ORANGE)):
        at = [i for i, (_, r) in enumerate(rows) if r["kind"] == kind]
        low, high = ([rows[i][1][key] for i in at] for key in ("p50_ms", "p95_ms"))
        ax.hlines(at, low, high, color=color, linewidth=2)
        ax.scatter(
            low,
            at,
            s=70,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=words["encoder" if kind == "encoder" else "llm"],
        )
    for i, (_, r) in enumerate(rows):
        ax.annotate(
            show(r["p50_ms"], "ms", lang == "ru"),
            (r["p50_ms"], i),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            color=INK,
        )
    names = []
    for name, _ in rows:
        model, engine = next((m, e) for m in MODELS for e in ENGINES if name == f"{m}-{e}")
        engine_name, place = ENGINES[engine]
        names.append(f"{MODELS[model]}, {engine_name}, {words[place]}")
    ax.set_yticks(range(len(rows)), names)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_xlim(min(r["p50_ms"] for _, r in rows) / 2, max(r["p95_ms"] for _, r in rows) * 1.5)
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if ax.get_xlim()[1] > t]
    ax.set_xticks(ticks, [str(t).replace(".", "," if lang == "ru" else ".") for t in ticks])
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"cost.{lang}.png")
    plt.close(fig)


def main() -> None:
    results = json.loads(RESULTS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in WORDS:
        learning_curve(results, lang)
        if results["cost"]:
            cost(results, lang)
    print(f"figures are in {OUT}")


if __name__ == "__main__":
    main()
