"""How far a result could move if other, similar days had been drawn."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from typing import NamedTuple

from . import _checks


class Interval(NamedTuple):
    """A result and the range that resampling gives for it."""

    estimate: float
    low: float
    high: float


def bootstrap_interval(
    statistic: Callable[..., float],
    *series: Iterable[float],
    block_length: float,
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Approximate percentile interval for ``statistic(*series)``, by stationary bootstrap.

    Each resample has as many values as the series and is made of runs taken from it, with
    an average run length of ``block_length``. All series are resampled at the same
    positions, so values that belong together stay together.

    It assumes that the values keep behaving in the same way throughout the series. Use a
    ``block_length`` of 1 if they are also independent, and more if neighbours are related,
    up to the length of the series.
    A value that is too small usually makes the interval too narrow.

    Raises ValueError if the statistic is infinite or not a number for any resample.
    """
    columns = [_checks.numbers(v, f"series {i}") for i, v in enumerate(series, start=1)]
    if not columns or len(columns[0]) < 2:
        raise ValueError("resampling needs at least one series with two values")
    size = len(columns[0])
    if any(len(column) != size for column in columns):
        raise ValueError("all series must have the same length")
    if not _checks.holds(lambda: 1.0 <= block_length <= size):
        raise ValueError(
            f"block_length must be from 1 to the length of the series ({size}), "
            f"got {block_length!r}"
        )
    resamples = _checks.whole(resamples, "resamples", minimum=2)
    if not _checks.holds(lambda: 0.0 < level < 1.0):
        raise ValueError(f"level must be between 0 and 1, got {level!r}")

    def measure(sample: Iterable[list[float]]) -> float:
        result = statistic(*sample)
        value = _checks.as_float(result)
        if not math.isfinite(value):
            raise ValueError(f"the statistic returned {result!r}, so it has no interval")
        return value

    estimate = measure(columns)
    rng = random.Random(seed)
    results: list[float] = []
    for _ in range(resamples):
        picks = _resample_positions(size, block_length, rng)
        results.append(measure([column[i] for i in picks] for column in columns))
    results.sort()
    tail = (1.0 - level) / 2.0
    # Between values one digit apart, rounding can swap the two ends.
    low, high = sorted((_quantile(results, tail), _quantile(results, 1.0 - tail)))
    return Interval(estimate, low, high)


def _resample_positions(size: int, block_length: float, rng: random.Random) -> list[int]:
    """Positions for one resample. Runs have geometric lengths and wrap past the end."""
    restart = 1.0 / block_length
    position = int(rng.random() * size)
    positions = [position]
    for _ in range(size - 1):
        position = int(rng.random() * size) if rng.random() < restart else (position + 1) % size
        positions.append(position)
    return positions


def _quantile(ordered: list[float], q: float) -> float:
    """Quantile of sorted values, with linear interpolation between neighbours."""
    rank = q * (len(ordered) - 1)
    below = math.floor(rank)
    above = min(below + 1, len(ordered) - 1)
    low, high = ordered[below], ordered[above]
    weight = rank - below
    # high - low could overflow. Rounding may leave the gap by one digit, so keep it inside.
    return min(max((1.0 - weight) * low + weight * high, low), high)
