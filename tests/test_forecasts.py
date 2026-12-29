"""Each score against a case worked by hand, against scikit-learn, and for how it behaves."""

import math

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, r2_score
from sklearn.metrics import log_loss as sklearn_log_loss

from costreplay import (
    ReliabilityBin,
    brier_parts,
    brier_score,
    brier_skill_score,
    calibration_error,
    log_loss,
    reliability_table,
    score_forecast,
)

# The case worked by hand in docs/scores.md.
FORECASTS = [0.9, 0.9, 0.2, 0.6]
OUTCOMES = [1, 0, 0, 1]


def random_case(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    forecasts = rng.beta(0.8, 0.8, size=500)
    return forecasts, (rng.random(500) < 0.2 + 0.6 * forecasts).astype(int)


def test_scores_match_the_case_worked_by_hand() -> None:
    score = score_forecast(FORECASTS, OUTCOMES, reference=[0.5] * 4)

    assert score.count == 4
    assert score.brier == pytest.approx(0.255)
    assert score.log_loss == pytest.approx(0.7854787)
    assert score.calibration_error == pytest.approx(0.35)
    assert score.skill == pytest.approx(-0.02)
    assert score.parts.reliability == pytest.approx(0.13)
    assert score.parts.resolution == pytest.approx(0.125)
    assert score.parts.uncertainty == pytest.approx(0.25)
    assert score.parts.within_bin == pytest.approx(0.0)


def test_score_forecast_uses_the_requested_bin_count() -> None:
    score = score_forecast(FORECASTS, OUTCOMES, reference=[0.5] * 4, bins=1)

    assert score.calibration_error == pytest.approx(calibration_error(FORECASTS, OUTCOMES, bins=1))
    assert score.parts == brier_parts(FORECASTS, OUTCOMES, bins=1)
    assert score.calibration_error != pytest.approx(calibration_error(FORECASTS, OUTCOMES, bins=10))


def test_reliability_table_matches_the_case_worked_by_hand() -> None:
    table = reliability_table(FORECASTS, OUTCOMES)

    assert [b.count for b in table] == [1, 1, 2]
    assert [b.mean_forecast for b in table] == pytest.approx([0.2, 0.6, 0.9])
    assert [b.observed_rate for b in table] == pytest.approx([0.0, 1.0, 0.5])


def test_within_bin_part_matches_a_case_worked_by_hand() -> None:
    # One bin: variance of the forecasts 0.01, minus twice a covariance of 0.05.
    parts = brier_parts([0.2, 0.4], [0, 1], bins=1)

    assert parts.within_bin == pytest.approx(0.01 - 0.10)
    assert parts.reliability == pytest.approx(0.04)
    assert parts.resolution == 0.0


def test_within_bin_part_can_be_zero_because_its_terms_cancel() -> None:
    # The second case worked by hand in docs/scores.md.
    forecasts, outcomes = [0.25] * 4 + [0.75] * 4, [1, 0, 0, 0, 1, 1, 0, 0]

    assert brier_score(forecasts, outcomes) == 0.25
    assert brier_parts(forecasts, outcomes, bins=1).within_bin == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("seed", range(5))
def test_scores_match_scikit_learn(seed: int) -> None:
    forecasts, outcomes = random_case(seed)
    observed, said = calibration_curve(outcomes, forecasts, n_bins=10, strategy="uniform")
    counts = np.histogram(forecasts, bins=10, range=(0, 1))[0]
    counts = counts[counts > 0]
    table = reliability_table(forecasts, outcomes)

    assert brier_score(forecasts, outcomes) == pytest.approx(brier_score_loss(outcomes, forecasts))
    assert log_loss(forecasts, outcomes) == pytest.approx(sklearn_log_loss(outcomes, forecasts))
    assert [b.mean_forecast for b in table] == pytest.approx(said)
    assert [b.observed_rate for b in table] == pytest.approx(observed)
    assert calibration_error(forecasts, outcomes) == pytest.approx(
        np.average(np.abs(observed - said), weights=counts)
    )


@pytest.mark.parametrize("seed", range(5))
def test_skill_against_the_average_outcome_is_r_squared(seed: int) -> None:
    forecasts, outcomes = random_case(seed)
    average = [outcomes.mean()] * len(outcomes)

    assert brier_skill_score(forecasts, outcomes, average) == pytest.approx(
        r2_score(outcomes, forecasts)
    )


@pytest.mark.parametrize("bins", [1, 3, 10, 50])
def test_parts_add_up_to_the_brier_score(bins: int) -> None:
    forecasts, outcomes = random_case(seed=11)
    parts = brier_parts(forecasts, outcomes, bins)

    assert brier_score(forecasts, outcomes) == pytest.approx(
        parts.reliability - parts.resolution + parts.uncertainty + parts.within_bin
    )


def test_a_calibrated_forecast_can_still_be_useless() -> None:
    outcomes = [1, 0, 1, 0]
    score = score_forecast([0.5] * 4, outcomes, reference=[0.5] * 4)

    assert score.calibration_error == 0.0
    assert score.parts.resolution == 0.0
    assert score.skill == 0.0


def test_same_calls_with_too_much_confidence_score_worse() -> None:
    # Both are right on 6 days of 10. One says 60%, the other says 95%.
    outcomes = [1] * 6 + [0] * 4
    reference = [0.5] * 10
    honest = score_forecast([0.6] * 10, outcomes, reference=reference)
    loud = score_forecast([0.95] * 10, outcomes, reference=reference)

    assert honest.skill > 0 > loud.skill
    assert honest.calibration_error < loud.calibration_error
    assert honest.log_loss < loud.log_loss


@pytest.mark.parametrize("score", [brier_score, log_loss])
def test_telling_the_truth_gives_the_best_expected_score(score) -> None:
    # An event with a true chance of 70%, seen ten times.
    outcomes = [1] * 7 + [0] * 3
    by_forecast = {p: score([p / 100] * 10, outcomes) for p in range(5, 100, 5)}

    assert min(by_forecast, key=by_forecast.__getitem__) == 70


def test_log_loss_is_infinite_after_ruling_out_something_that_happened() -> None:
    assert log_loss([0.0, 0.5], [1, 0]) == math.inf
    assert log_loss([1.0, 0.5], [0, 0]) == math.inf
    assert log_loss([1.0, 0.0], [1, 0]) == 0.0


@pytest.mark.parametrize("bins", [5, 10, 20, 50, 100])
def test_a_forecast_on_an_edge_goes_into_the_bin_above(bins: int) -> None:
    for lower_edge in range(bins):
        on_edge, inside = lower_edge / bins, (lower_edge + 0.5) / bins
        assert [b.count for b in reliability_table([on_edge, inside], [0, 1], bins)] == [2]


def test_certain_forecasts_share_the_last_bin() -> None:
    assert reliability_table([1.0, 0.95], [1, 1]) == [ReliabilityBin(0.975, 1.0, 2)]


def test_iterators_and_booleans_are_accepted() -> None:
    outcomes = (bool(o) for o in OUTCOMES)
    score = score_forecast(iter(FORECASTS), outcomes, reference=iter([0.5] * 4))

    assert score.skill == pytest.approx(-0.02)


@pytest.mark.parametrize(
    ("forecasts", "outcomes", "message"),
    [
        ([], [], "no forecasts"),
        ([0.5], [1, 0], "1 forecasts but 2 outcomes"),
        ([1.2], [1], "between 0 and 1"),
        ([-0.1], [1], "between 0 and 1"),
        ([0.5, None], [1, 0], r"forecasts\[1\] is None, not a finite number"),
        ([0.5, math.nan], [1, 0], r"forecasts\[1\] is nan, not a finite number"),
        ([10**400], [1], r"forecasts\[0\] is .*, not a finite number"),
        ([0.5], [None], r"outcomes\[0\] is None"),
        ([0.5], [0.5], "must be 0 or 1"),
    ],
)
@pytest.mark.parametrize("score", [brier_score, log_loss, calibration_error, brier_parts])
def test_bad_input_is_refused(score, forecasts, outcomes, message) -> None:
    with pytest.raises(ValueError, match=message):
        score(forecasts, outcomes)


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ([0.5, 0.5, math.nan, 0.5], r"^reference\[2\] is nan"),
        ([0.5, 1.5, 0.5, 0.5], r"^reference\[1\] must be between 0 and 1"),
        ([0.5, 0.5, 0.5], "^reference: got 3 forecasts but 4 outcomes"),
    ],
)
def test_a_bad_reference_is_reported_as_the_reference(reference, message) -> None:
    with pytest.raises(ValueError, match=message):
        score_forecast([0.8, 0.3, 0.6, 0.9], [1, 0, 1, 1], reference=reference)
    with pytest.raises(ValueError, match=message):
        brier_skill_score([0.8, 0.3, 0.6, 0.9], [1, 0, 1, 1], reference)


def test_skill_needs_a_reference_that_can_be_beaten() -> None:
    with pytest.raises(ValueError, match="skill is undefined"):
        brier_skill_score([0.5], [1], [1.0])
    with pytest.raises(TypeError, match="reference"):
        score_forecast([0.5], [1])
    with pytest.raises(ValueError, match="skill is undefined"):
        score_forecast([0.5, 0.5], [1, 0], reference=[1, 0])


@pytest.mark.parametrize("bins", [0, -1, 2.5, 10.0, math.inf, None])
def test_bins_must_be_a_whole_number(bins) -> None:
    with pytest.raises(ValueError, match="bins must be a whole number of at least 1"):
        reliability_table([0.5], [1], bins=bins)
