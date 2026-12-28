"""Scores for probability forecasts of yes/no events.

Every function takes the forecasts (probabilities from 0 to 1) and the outcomes
(1 if the event happened, 0 if it did not) in the same order. The formula and
source for each score are in docs/scores.md.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import fmean

from . import _checks


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One group of similar forecasts and what happened when they were made."""

    mean_forecast: float
    observed_rate: float
    count: int


@dataclass(frozen=True, slots=True)
class BrierParts:
    """The Brier score, split into the reasons it is high or low.

    ``brier = reliability - resolution + uncertainty + within_bin``
    """

    reliability: float
    """Gap between what was said and what happened. Lower is better."""
    resolution: float
    """How well the forecasts separate likely events from unlikely ones. Higher is better."""
    uncertainty: float
    """How hard the events are to forecast. It does not depend on the forecaster."""
    within_bin: float
    """What the bins hide. If it is large next to reliability, try more bins. It can be zero
    because all forecasts in each bin are equal, or because its two terms cancel."""


@dataclass(frozen=True, slots=True)
class ForecastScore:
    """All scores for one forecaster."""

    count: int
    brier: float
    log_loss: float
    calibration_error: float
    skill: float
    parts: BrierParts


def brier_score(forecasts: Iterable[float], outcomes: Iterable[float]) -> float:
    """Mean squared gap between forecast and outcome.

    0 is perfect. Always saying 50% gives 0.25.
    """
    return fmean((p - o) ** 2 for p, o in _pairs(forecasts, outcomes))


def log_loss(forecasts: Iterable[float], outcomes: Iterable[float]) -> float:
    """Mean of ``-log(probability given to what happened)``, in nats. Lower is better.

    Infinite if the forecaster ever ruled out something that then happened.
    """
    pairs = _pairs(forecasts, outcomes)
    if any(p == 1.0 - o for p, o in pairs):
        return math.inf
    return fmean(-math.log(p) if o else -math.log1p(-p) for p, o in pairs)


def reliability_table(
    forecasts: Iterable[float], outcomes: Iterable[float], bins: int = 10
) -> list[ReliabilityBin]:
    """Group forecasts into equal-width bins and compare each group with what happened.

    Empty bins are left out. A forecast exactly on an edge belongs to the bin above it.
    scikit-learn puts it in the bin below.
    """
    return [
        ReliabilityBin(fmean(p for p, _ in group), fmean(o for _, o in group), len(group))
        for group in _groups(_pairs(forecasts, outcomes), bins)
    ]


def calibration_error(
    forecasts: Iterable[float], outcomes: Iterable[float], bins: int = 10
) -> float:
    """Average gap between stated probability and observed rate, weighted by bin size.

    Known as the expected calibration error (ECE). It depends on the number of bins,
    so compare forecasters with the same setting.
    """
    table = reliability_table(forecasts, outcomes, bins)
    gaps = math.fsum(b.count * abs(b.mean_forecast - b.observed_rate) for b in table)
    return gaps / sum(b.count for b in table)


def brier_parts(
    forecasts: Iterable[float], outcomes: Iterable[float], bins: int = 10
) -> BrierParts:
    """Split the Brier score into reliability, resolution, uncertainty and a binning term."""
    pairs = _pairs(forecasts, outcomes)
    base_rate = fmean(o for _, o in pairs)
    reliability = resolution = within_bin = 0.0
    for group in _groups(pairs, bins):
        said = fmean(p for p, _ in group)
        happened = fmean(o for _, o in group)
        reliability += len(group) * (said - happened) ** 2
        resolution += len(group) * (happened - base_rate) ** 2
        # Variance of the forecasts in the bin, minus twice their covariance with the outcomes.
        within_bin += math.fsum((p - said) * (p - said - 2 * (o - happened)) for p, o in group)
    return BrierParts(
        reliability=reliability / len(pairs),
        resolution=resolution / len(pairs),
        uncertainty=base_rate * (1.0 - base_rate),
        within_bin=within_bin / len(pairs),
    )


def brier_skill_score(
    forecasts: Iterable[float], outcomes: Iterable[float], reference: Iterable[float]
) -> float:
    """Share of the reference forecast's Brier score that these forecasts remove.

    1 is perfect, 0 is no better than the reference, below 0 is worse. For a fair
    comparison, the reference must have been available when the forecasts were made. A
    reference that made no error at all cannot be compared with, and raises ValueError.
    """
    observed = list(outcomes)
    reference_score = fmean((p - o) ** 2 for p, o in _pairs(reference, observed, "reference"))
    if reference_score == 0.0:
        raise ValueError("the reference forecast is perfect, so skill is undefined")
    return 1.0 - brier_score(forecasts, observed) / reference_score


def score_forecast(
    forecasts: Iterable[float],
    outcomes: Iterable[float],
    *,
    reference: Iterable[float],
    bins: int = 10,
) -> ForecastScore:
    """Compute every score at once.

    ``reference`` is required because a Brier score means little on its own. See
    `running_base_rate` and `persistence` for simple references.
    """
    said, observed = list(forecasts), list(outcomes)
    return ForecastScore(
        count=len(said),
        brier=brier_score(said, observed),
        log_loss=log_loss(said, observed),
        calibration_error=calibration_error(said, observed, bins),
        skill=brier_skill_score(said, observed, reference),
        parts=brier_parts(said, observed, bins),
    )


def _pairs(
    forecasts: Iterable[float], outcomes: Iterable[float], name: str = "forecasts"
) -> list[tuple[float, float]]:
    said = _checks.probabilities(forecasts, name)
    observed = _checks.outcomes(outcomes)
    if len(said) != len(observed):
        raise ValueError(f"{name}: got {len(said)} forecasts but {len(observed)} outcomes")
    if not said:
        raise ValueError("there are no forecasts to score")
    return list(zip(said, observed, strict=True))


def _groups(pairs: list[tuple[float, float]], bins: int) -> list[list[tuple[float, float]]]:
    bins = _checks.whole(bins, "bins", minimum=1)
    # Compare with the edges themselves: int(0.57 * 100) is 56, one bin too low.
    edges = [i / bins for i in range(1, bins)]
    groups: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for pair in pairs:
        groups[bisect_right(edges, pair[0])].append(pair)
    return [group for group in groups if group]
