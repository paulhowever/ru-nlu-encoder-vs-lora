"""Figures for the pages, drawn from results/results.json.

python -m runlu.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from runlu.render import RESULTS, ROOT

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
WORDS = {
    "en": {
        "curve": "Exact match by the number of labelled commands",
        "labelled": "Labelled training commands (log scale)",
        "exact": "Exact match on test, %",
        "cost": "Exact match and the time of one request",
        "latency": "Median time of one request, ms (log scale)",
        "encoder": "Encoder",
        "llm": "Qwen3-0.6B + LoRA",
    },
    "ru": {
        "curve": "Точное совпадение и число размеченных команд",
        "labelled": "Размеченных команд в обучении (лог. шкала)",
        "exact": "Точное совпадение на test, %",
        "cost": "Точное совпадение и время одного запроса",
        "latency": "Медиана времени одного запроса, мс (лог. шкала)",
        "encoder": "Кодировщик",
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
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"learning-curve.{lang}.png")
    plt.close(fig)


def cost(results: dict, lang: str) -> None:
    words = WORDS[lang]
    fig, ax = _axes(words["cost"], words["latency"], words["exact"])
    for kind, color in (("encoder", BLUE), ("lora", ORANGE)):
        rows = [r for r in results["cost"].values() if r["kind"] == kind]
        ax.scatter(
            [r["p50_ms"] for r in rows],
            [r["exact_match"] * 100 for r in rows],
            s=70,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=words["encoder" if kind == "encoder" else "llm"],
        )
    for name, r in results["cost"].items():
        ax.annotate(
            name,
            (r["p50_ms"], r["exact_match"] * 100),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=INK,
        )
    lowest = min(r["p50_ms"] for r in results["cost"].values())
    highest = max(r["p50_ms"] for r in results["cost"].values())
    ticks = [
        t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lowest / 2 <= t <= highest * 2
    ]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.margins(x=0.14, y=0.18)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="best")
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
