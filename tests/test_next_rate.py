import pytest

from runlu.next_rate import next_rate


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
