import pytest

from runlu.next_rate import next_length, next_rate


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({1e-4: 0.48, 2e-4: 0.52, 5e-4: 0.54}, 1e-3),
        ({1e-4: 0.48, 2e-4: 0.52, 5e-4: 0.54, 1e-3: 0.55}, 2e-3),
        ({5e-5: 0.48, 1e-4: 0.47, 3e-4: 0.46}, 2e-5),
        ({1e-4: 0.48, 2e-4: 0.52, 5e-4: 0.54, 1e-3: 0.53}, None),
        ({2e-5: 0.50, 3e-5: 0.51, 5e-5: 0.51}, None),
    ],
)
def test_the_search_goes_on_only_while_the_best_rate_is_at_an_edge(scores, expected):
    assert next_rate(scores) == (pytest.approx(expected) if expected else None)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({60: 0.20, 120: 0.25, 240: 0.28}, 480),
        ({60: 0.28, 120: 0.25, 240: 0.24}, 30),
        ({60: 0.20, 120: 0.28, 240: 0.25}, None),
        ({120: 0.28, 240: 0.28, 60: 0.2}, None),
        ({1: 0.3, 2: 0.2}, None),
    ],
)
def test_the_length_of_training_follows_the_same_rule(scores, expected):
    assert next_length(scores) == expected
