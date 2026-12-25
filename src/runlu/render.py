"""README files are rendered from templates, so that no result on them is typed by hand.

    python -m runlu.render          # writes the pages
    python -m runlu.render --check  # fails if a page is not what the results give

A placeholder is `{{path.in.results|format}}`.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "results.json"
PAGES = {
    "templates/README.md": "README.md",
    "templates/README.ru.md": "README.ru.md",
    "templates/report.md": "docs/report.md",
    "templates/MODEL_CARD.md": "MODEL_CARD.md",
}
MARKER = "<!-- first screen ends -->"
_PLACEHOLDER = re.compile(r"\{\{([^{}|]+)\|(\w+)\}\}")


def _signed(value: float, digits: int = 1) -> str:
    text = f"{abs(value):.{digits}f}"
    return text if float(text) == 0 else ("+" if value > 0 else "−") + text


def _short(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 9.95 else f"{value:.1f}"


FORMATS = {
    "pct": lambda v: f"{v * 100 + 1e-9:.1f}",
    "pct2": lambda v: f"{v * 100 + 1e-9:.2f}",
    "pp": lambda v: _signed(v * 100),
    "int": lambda v: f"{round(v):,}",
    "ms": _short,
    "times": _short,
    "gib": lambda v: f"{v:.1f}",
    "min": lambda v: _short(v / 60),
    "text": str,
}


def lookup(results, path: str):
    """Follow a dotted path. A key may hold dots itself, as `qwen3-0.6b-lora` does."""
    if isinstance(results, list):
        key, _, rest = path.partition(".")
        return lookup(results[int(key)], rest) if rest else results[int(key)]
    if path in results:
        return results[path]
    for key in sorted(results, key=len, reverse=True):
        if path.startswith(key + "."):
            return lookup(results[key], path[len(key) + 1 :])
    raise KeyError(path)


def show(value, form: str, russian: bool = False) -> str:
    """A number as the reader of the page writes it: 1,151 and 67.9, or 1 151 and 67,9."""
    text = FORMATS[form](value)
    if russian and form != "text":
        text = text.replace(",", "\u00a0").replace(".", ",")
    return text


def render(template: str, results: dict, russian: bool = False) -> str:
    return _PLACEHOLDER.sub(
        lambda m: show(lookup(results, m.group(1)), m.group(2), russian), template
    )


def first_screen(text: str) -> str:
    return text.split(MARKER)[0]


def bare_numbers(template: str) -> list[str]:
    """Numbers typed by hand: outside placeholders, code, links and names such as Qwen3-0.6B."""
    text = _PLACEHOLDER.sub(" ", template)
    text = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)|https?://\S+|<[^>]+>", " ", text, flags=re.S)
    return re.findall(r"(?<![\w.\-–])\d+(?:[.,]\d+)*(?![\w\-]|\.\d)", text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = json.loads(RESULTS.read_text())
    stale = []
    for source, target in PAGES.items():
        if not (ROOT / source).exists():
            continue
        page = render((ROOT / source).read_text(), results, target.endswith(".ru.md"))
        if args.check:
            if not (ROOT / target).exists() or (ROOT / target).read_text() != page:
                stale.append(target)
        else:
            (ROOT / target).parent.mkdir(exist_ok=True)
            (ROOT / target).write_text(page)
    if stale:
        raise SystemExit(f"stale pages: {', '.join(stale)}; run `make pages`")
    print("pages are up to date" if args.check else "pages are written")


if __name__ == "__main__":
    main()
