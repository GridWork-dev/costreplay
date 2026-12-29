import math

import pytest

from costreplay import brier_score, persistence, running_base_rate, shrink


def test_running_base_rate_matches_a_case_worked_by_hand() -> None:
    # Laplace: (1 + earlier events that happened) / (2 + earlier events).
    assert running_base_rate([1, 1, 0, 1]) == pytest.approx([1 / 2, 2 / 3, 3 / 4, 3 / 5])


def test_running_base_rate_never_uses_the_outcome_it_forecasts() -> None:
    past = [1, 0, 1, 1]

    assert running_base_rate([*past, 0]) == running_base_rate([*past, 1])


def test_prior_counts_as_much_as_its_weight() -> None:
    # A prior of 10% worth eight outcomes, then two events that happened.
    assert running_base_rate([1, 1, 0], prior=0.1, prior_weight=8) == pytest.approx(
        [0.1, 1.8 / 9, 2.8 / 10]
    )


def test_running_base_rate_returns_prior_first_even_for_subnormal_weight() -> None:
    assert running_base_rate([1, 0], prior=0.5, prior_weight=math.ulp(0.0))[0] == 0.5


def test_persistence_repeats_the_forecast_before() -> None:
    assert persistence([0.2, 0.7, 0.9]) == [0.5, 0.2, 0.7]
    assert persistence([0.2, 0.7], first=0.4) == [0.4, 0.2]
    assert persistence([]) == []


def test_shrink_moves_forecasts_toward_the_target() -> None:
    assert shrink([0.0, 0.5, 1.0], toward=0.5, weight=0.5) == pytest.approx([0.25, 0.5, 0.75])
    assert shrink([0.1, 0.9], toward=0.3, weight=0.0) == [0.1, 0.9]
    assert shrink([0.1, 0.9], toward=0.3, weight=1.0) == [0.3, 0.3]


def test_shrink_stays_inside_its_endpoints_and_preserves_equal_values() -> None:
    value = 0.9351231271393968
    assert shrink([value], toward=value, weight=0.7439650399197393) == [value]


def test_shrink_repairs_an_overconfident_forecast() -> None:
    outcomes = [1] * 6 + [0] * 4
    loud = [0.95] * 10

    assert brier_score(shrink(loud, toward=0.5, weight=0.7), outcomes) < brier_score(loud, outcomes)


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="must be 0 or 1"):
        running_base_rate([0.3])
    with pytest.raises(ValueError, match=r"outcomes\[1\] is None"):
        running_base_rate([1, None])
    with pytest.raises(ValueError, match="weight must be between"):
        shrink([0.5], toward=0.5, weight=1.5)
    with pytest.raises(ValueError, match="weight must be between"):
        shrink([0.5], toward=0.5, weight=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="toward must be between"):
        shrink([0.5], toward="0.5", weight=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="first must be between"):
        persistence([0.5], first=2)
    with pytest.raises(ValueError, match="first must be between"):
        persistence([0.5], first=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prior must be between"):
        running_base_rate([1], prior=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("weight", [0, -1, math.inf, math.nan, None, "2", 10**400])
def test_prior_weight_must_be_finite_and_positive(weight) -> None:
    with pytest.raises(ValueError, match="prior_weight must be a finite number above 0"):
        running_base_rate([1, 0], prior_weight=weight)
