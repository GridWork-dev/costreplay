"""Simple forecasts that a real forecast has to beat, and one simple repair."""

from __future__ import annotations

from collections.abc import Iterable

from . import _checks


def running_base_rate(
    outcomes: Iterable[float], *, prior: float = 0.5, prior_weight: float = 2.0
) -> list[float]:
    """For each event, forecast the share of earlier events that happened.

    Only earlier outcomes are used, so the result is a fair reference for
    `score_forecast`. ``prior`` is the forecast before any outcome is known, and it
    counts as much as ``prior_weight`` outcomes. The defaults give Laplace's rule of
    succession.
    """
    prior = _checks.probability(prior, "prior")
    prior_weight = _checks.positive(prior_weight, "prior_weight")
    forecasts: list[float] = []
    happened = 0.0
    for seen, outcome in enumerate(_checks.outcomes(outcomes)):
        forecasts.append(
            prior if seen == 0 else (prior * prior_weight + happened) / (prior_weight + seen)
        )
        happened += outcome
    return forecasts


def persistence(forecasts: Iterable[float], *, first: float = 0.5) -> list[float]:
    """Repeat the previous forecast: yesterday's number is today's forecast.

    Use it as a reference to see whether each update added anything.
    """
    first = _checks.probability(first, "first")
    said = _checks.probabilities(forecasts, "forecasts")
    return [first, *said][: len(said)]


def shrink(forecasts: Iterable[float], *, toward: float, weight: float) -> list[float]:
    """Pull every forecast toward one value, a simple repair for overconfidence.

    ``weight`` 0 changes nothing and 1 replaces every forecast with ``toward``. Choose
    it on past data, not on the events you are about to score.
    """
    toward = _checks.probability(toward, "toward")
    weight = _checks.probability(weight, "weight")
    said = _checks.probabilities(forecasts, "forecasts")
    # Rounding may leave the gap by one digit, so keep it inside.
    return [
        min(max((1.0 - weight) * p + weight * toward, min(p, toward)), max(p, toward)) for p in said
    ]
