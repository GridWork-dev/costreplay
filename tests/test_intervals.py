import math
import random
import re
from itertools import pairwise
from statistics import fmean

import numpy as np
import pytest
from scipy import stats

from costreplay import bootstrap_interval, log_loss
from costreplay.intervals import _quantile, _resample_positions


def width(values, block_length: float) -> float:
    interval = bootstrap_interval(fmean, values, block_length=block_length, resamples=400)
    return interval.high - interval.low


def test_interval_matches_scipy_for_independent_values() -> None:
    values = np.random.default_rng(1).exponential(size=200)
    ours = bootstrap_interval(fmean, values, block_length=1, resamples=4000)
    scipys = stats.bootstrap(
        (values,), np.mean, method="percentile", n_resamples=4000, rng=2
    ).confidence_interval

    assert ours.estimate == pytest.approx(values.mean())
    # Two sets of random draws agree to within a few percent of the interval's width.
    tolerance = 0.05 * (scipys.high - scipys.low)
    assert ours.low == pytest.approx(scipys.low, abs=tolerance)
    assert ours.high == pytest.approx(scipys.high, abs=tolerance)


def test_quantile_matches_numpy() -> None:
    ordered = sorted(np.random.default_rng(5).normal(size=101))

    for q in (0.0, 0.025, 0.333, 0.5, 0.975, 1.0):
        assert _quantile(ordered, q) == pytest.approx(np.quantile(ordered, q))


def test_runs_have_the_requested_average_length() -> None:
    positions = _resample_positions(50_000, 20, random.Random(0))
    breaks = sum(after != (before + 1) % 50_000 for before, after in pairwise(positions))

    assert 50_000 / (breaks + 1) == pytest.approx(20, rel=0.05)


def test_runs_wrap_so_that_every_position_is_equally_likely() -> None:
    rng = random.Random(0)
    counts = np.bincount(
        [p for _ in range(4000) for p in _resample_positions(10, 4, rng)], minlength=10
    )

    assert counts / counts.sum() == pytest.approx(np.full(10, 0.1), abs=0.01)


def test_longer_blocks_widen_the_interval_when_neighbours_are_related() -> None:
    rng = np.random.default_rng(7)
    related = [0.0]
    for shock in rng.normal(size=600):
        related.append(0.9 * related[-1] + shock)

    assert width(related, block_length=30) > 2 * width(related, block_length=1)


def test_series_are_resampled_together() -> None:
    # Every pair differs by exactly 1. Resampled apart, the difference would vary.
    low = [float(v) for v in np.random.default_rng(8).normal(size=50)]
    interval = bootstrap_interval(
        lambda a, b: fmean(b) - fmean(a), low, [v + 1 for v in low], block_length=1, resamples=50
    )

    assert interval.low == pytest.approx(1.0)
    assert interval.high == pytest.approx(1.0)


def test_same_seed_gives_the_same_interval() -> None:
    values = [1.0, 5.0, 2.0, 8.0, 3.0]
    first, second, other = (
        bootstrap_interval(fmean, values, block_length=2, resamples=50, seed=seed)
        for seed in (1, 1, 2)
    )

    assert first == second != other


@pytest.mark.parametrize(
    ("series", "options", "message"),
    [
        ([], {}, "at least one series"),
        ([[1.0]], {}, "two values"),
        ([[1.0, 2.0], [1.0]], {}, "same length"),
        ([[1.0, None]], {}, r"series 1\[1\] is None"),
        ([[1.0, 2.0], [math.nan, 1.0]], {}, r"series 2\[0\] is nan"),
        ([[1.0, 2.0]], {"block_length": 0.5}, "block_length must be from 1 to"),
        ([[1.0, 2.0]], {"block_length": 2.5}, "block_length must be from 1 to"),
        ([[1.0, 2.0]], {"block_length": math.inf}, "block_length must be from 1 to"),
        ([[1.0, 2.0]], {"block_length": math.nan}, "block_length must be from 1 to"),
        ([[1.0, 2.0]], {"block_length": None}, "block_length must be from 1 to"),
        ([[1.0, 2.0]], {"resamples": 1}, "resamples must be a whole number"),
        ([[1.0, 2.0]], {"resamples": 99.5}, "resamples must be a whole number"),
        ([[1.0, 2.0]], {"level": 0.0}, "level"),
        ([[1.0, 2.0]], {"level": -0.5}, "level"),
        ([[1.0, 2.0]], {"level": 1.0}, "level"),
        ([[1.0, 2.0]], {"level": math.nan}, "level"),
        ([[1.0, 2.0]], {"level": None}, "level"),
    ],
)
def test_bad_input_is_refused(series, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_interval(lambda *s: 0.0, *series, **{"block_length": 1, **options})


def test_two_values_give_the_range_worked_by_hand() -> None:
    # Means of 0, 1 and 2 have chances 1/4, 1/2, 1/4 for single draws, 1/8, 3/4, 1/8 for runs of 2.
    single, runs = (
        bootstrap_interval(fmean, [0, 2], block_length=length, level=0.6) for length in (1, 2)
    )

    assert single == (1, 0, 2)
    assert runs == (1, 1, 1)


@pytest.mark.parametrize("bad", [math.inf, math.nan, None, "n/a", 10**400])
def test_a_statistic_without_a_finite_value_has_no_interval(bad) -> None:
    # The value is fine for the data as given, and bad for some of the resamples.
    def mostly_fine(values: list[float]) -> float:
        return 0.0 if values == [1.0, 2.0] else bad

    with pytest.raises(
        ValueError, match=re.escape(f"the statistic returned {bad!r}, so it has no interval")
    ):
        bootstrap_interval(mostly_fine, [1.0, 2.0], block_length=1)


def test_infinite_log_loss_has_no_interval() -> None:
    with pytest.raises(ValueError, match="the statistic returned inf"):
        bootstrap_interval(log_loss, [0.0, 0.5, 0.5], [1, 0, 1], block_length=1)


def test_interval_ends_stay_finite_at_the_largest_floats() -> None:
    interval = bootstrap_interval(
        lambda sample: sample[0], [-1e308, 1e308], block_length=1, resamples=2
    )

    assert math.isfinite(interval.low)
    assert math.isfinite(interval.high)


def test_interval_of_equal_values_is_that_value() -> None:
    value = -1 / 3

    interval = bootstrap_interval(fmean, [value] * 20, block_length=1, resamples=50)

    assert interval.low <= interval.high
    assert interval.low == interval.high == pytest.approx(value)


def test_interval_ends_stay_in_order_when_values_differ_by_one_digit() -> None:
    series = [0.29, 0.01 + 0.28]
    assert series[0] != series[1]

    interval = bootstrap_interval(fmean, series, block_length=1, resamples=2)

    assert (interval.low, interval.high) == (min(series), max(series))


@pytest.mark.parametrize("q", [0.0, 0.025, 0.3, 0.5, 0.975, 1.0])
def test_quantile_matches_numpy_and_never_leaves_the_data(q: float) -> None:
    for values in np.random.default_rng(2).normal(size=(200, 7)):
        ordered = sorted(values.tolist())

        result = _quantile(ordered, q)

        assert result == pytest.approx(np.quantile(ordered, q))
        assert ordered[0] <= result <= ordered[-1]
