"""No result on a page is typed by hand: pages are rendered from results/results.json."""

import json

import pytest

from runlu.render import MARKER, PAGES, RESULTS, ROOT, bare_numbers, lookup, render

READMES = [("templates/README.md", "README.md"), ("templates/README.ru.md", "README.ru.md")]


@pytest.mark.parametrize(("source", "target"), PAGES.items())
def test_page_is_what_the_results_give(source, target):
    results = json.loads(RESULTS.read_text())
    assert (ROOT / target).read_text() == render((ROOT / source).read_text(), results)


@pytest.mark.parametrize(("source", "target"), READMES)
def test_readme_template_has_no_number_typed_by_hand(source, target):
    template = (ROOT / source).read_text()
    assert MARKER in template
    allowed = {"2026", "4.0", "1.1", "1.0"}  # the year and the versions of licence and dataset
    assert [n for n in bare_numbers(template) if n not in allowed] == []


def test_a_key_with_dots_in_it_is_found():
    results = {"q": {"m-0.6b": {"x": [1, {"y": 2}]}, "m-0.6b-v": {"x": 3}}}
    assert lookup(results, "q.m-0.6b.x.1.y") == 2
    assert lookup(results, "q.m-0.6b-v.x") == 3
    with pytest.raises(KeyError):
        lookup(results, "q.m-0.6b.z")
