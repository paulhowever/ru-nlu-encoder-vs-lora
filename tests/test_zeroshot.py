from runlu.data import Slot
from runlu.textform import Parse
from runlu.zeroshot import answer_schema, fixed_sample, read_json_answer


def test_sample_is_fixed_and_in_file_order():
    items = list(range(1000))
    a = fixed_sample(items, 300)
    assert a == fixed_sample(items, 300) == sorted(a) and len(set(a)) == 300


def test_schema_allows_only_known_names():
    schema = answer_schema(["alarm_set"], ["time"])
    assert schema["properties"]["intent"]["enum"] == ["alarm_set"]
    item = schema["properties"]["slots"]["items"]
    assert item["properties"]["type"]["enum"] == ["time"]


def test_json_answer_is_read_and_broken_json_is_an_empty_answer():
    text = '{"intent": "alarm_set", "slots": [{"type": "time", "value": " пять  утра "}]}'
    assert read_json_answer(text) == Parse("alarm_set", (Slot("time", "пять утра"),))
    assert read_json_answer('{"intent": "alarm_set", "slots": [{"ty') == Parse("", ())
    empty = '{"intent": "x", "slots": [{"type": "time", "value": ""}]}'
    assert read_json_answer(empty) == Parse("x", ())
