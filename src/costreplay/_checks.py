"""Input checks shared by the public functions. Each one raises ValueError and names the value."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable


def as_float(value: float) -> float:
    """Return the value as a float, or NaN if it is missing, no number, or too large for a float."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def holds(comparison: Callable[[], bool]) -> bool:
    """Whether the comparison is true. One that cannot be made, as with None or text, is not."""
    try:
        return comparison()
    except (TypeError, OverflowError):
        return False


def numbers(values: Iterable[float], name: str) -> list[float]:
    """Return the values as finite floats. Missing values are refused, never skipped."""
    checked: list[float] = []
    for position, value in enumerate(values):
        number = as_float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"{name}[{position}] is {value!r}, not a finite number. "
                "Remove or fill missing values first"
            )
        checked.append(number)
    return checked


def probability(value: float, name: str) -> float:
    """Return the value if it is a number from 0 to 1."""
    if not holds(lambda: 0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    return float(value)


def probabilities(values: Iterable[float], name: str) -> list[float]:
    """Return the values as floats from 0 to 1."""
    return [probability(v, f"{name}[{i}]") for i, v in enumerate(numbers(values, name))]


def outcomes(values: Iterable[float]) -> list[float]:
    """Return the outcomes as floats that are 0 or 1."""
    checked = numbers(values, "outcomes")
    for position, value in enumerate(checked):
        if value not in (0.0, 1.0):
            raise ValueError(f"outcomes[{position}] must be 0 or 1, got {value}")
    return checked


def positive(value: float, name: str) -> float:
    """Return the value if it is finite and above 0."""
    if not holds(lambda: math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be a finite number above 0, got {value!r}")
    return float(value)


def share(value: float, name: str) -> None:
    """Refuse the value unless it is at least 0 and below 1."""
    if not holds(lambda: 0.0 <= value < 1.0):
        raise ValueError(f"{name} must be at least 0 and below 1, got {value!r}")


def whole(value: int, name: str, *, minimum: int) -> int:
    """Return the value if it is a whole number that is large enough."""
    try:
        number = operator.index(value)
    except TypeError:
        number = minimum - 1
    if number < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {value!r}")
    return number
