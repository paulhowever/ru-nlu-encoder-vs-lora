import pytest

from runlu.render import FORMATS, bare_numbers, first_screen, render


def test_render_puts_values_in_and_refuses_unknown_ones():
    results = {"a": {"b-c": {"v": 0.6625}}, "n": 11514, "list": [{"x": 3}]}
    text = "{{a.b-c.v|pct}} of {{n|int}}, {{list.0.x|int}}"
    assert render(text, results) == "66.3 of 11,514, 3"
    with pytest.raises(KeyError):
        render("{{a.nope|pct}}", results)


def test_formats():
    assert FORMATS["pp"](0.0123) == "+1.2" and FORMATS["pp"](-0.0123) == "−1.2"
    assert FORMATS["ms"](4.26) == "4.3" and FORMATS["ms"](142.3) == "142"
    assert FORMATS["gib"](1.234) == "1.2" and FORMATS["times"](31.4) == "31"
    assert FORMATS["times"](3.14) == "3.1"


def test_bare_numbers_finds_what_was_typed_by_hand():
    text = "score 66.2 in `code 5` and [a 7](http://x/8) but {{a|pct}} and Qwen3-0.6B, F1, int8"
    assert bare_numbers(text) == ["66.2", "7"]


def test_first_screen_ends_at_the_marker():
    assert first_screen("a 1\n<!-- first screen ends -->\nb 2") == "a 1\n"
