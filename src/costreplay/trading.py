"""Replay a list of positions over a list of prices and charge for every trade."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from statistics import fmean, stdev

from . import _checks


@dataclass(frozen=True, slots=True)
class Costs:
    """What one side of a trade costs, as a share of the amount traded (0.001 is 0.1%).

    Neither value has a default. A cost you forgot is an error, not a zero.
    """

    fee: float
    """Charged by the venue on every buy and every sell."""
    half_spread: float
    """Distance from the middle price to the price you actually get."""

    def __post_init__(self) -> None:
        for name, value in (("fee", self.fee), ("half_spread", self.half_spread)):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be at least 0 and below 1, got {value}")


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Profit before costs, each cost on its own, and the account value over time."""

    capital: float
    gross_profit: float
    fees: float
    spread: float
    funding: float
    """Paid if positive, received if negative."""
    traded: float
    """Value of everything bought plus everything sold."""
    equity_before_costs: tuple[float, ...]
    equity_after_costs: tuple[float, ...]

    @property
    def net_profit(self) -> float:
        """Profit after fees, spread and funding."""
        return self.gross_profit - self.fees - self.spread - self.funding

    @property
    def break_even_cost(self) -> float:
        """Cost per side (fee plus half spread) at which the net profit would be zero.

        Negative if there is nothing left to pay costs with once funding is paid.
        """
        if self.traded == 0.0:
            raise ValueError("nothing was traded, so there is no break-even cost")
        return (self.gross_profit - self.funding) / self.traded


def backtest(
    prices: Iterable[float],
    positions: Iterable[float],
    *,
    costs: Costs,
    funding_rates: Iterable[float],
    capital: float,
) -> BacktestResult:
    """Replay ``positions`` over ``prices``.

    ``positions[t]`` is the number of units held from ``prices[t]`` to ``prices[t + 1]``,
    negative for a short position, so there is one fewer position than prices. Decide it
    with information from time ``t`` or earlier: this function cannot tell if you peeked.
    The replay starts and ends with nothing held, so the first purchase and the final
    sale are both charged.

    ``funding_rates[t]`` is the share of the position's value at ``prices[t]`` that long
    holders pay to short holders over the same period. Use zeros for an asset without
    funding.
    """
    marks = _checks.numbers(prices, "prices")
    held = _checks.numbers(positions, "positions")
    rates = _checks.numbers(funding_rates, "funding_rates")
    if len(marks) < 2:
        raise ValueError("a backtest needs at least two prices")
    if min(marks) <= 0.0:
        raise ValueError(f"prices must be above 0, got {min(marks)}")
    if not len(held) == len(rates) == len(marks) - 1:
        raise ValueError(
            f"{len(marks)} prices need {len(marks) - 1} positions and funding rates, "
            f"got {len(held)} and {len(rates)}"
        )
    capital = _checks.positive(capital, "capital")

    gains = [
        units * (end - start) for units, (start, end) in zip(held, pairwise(marks), strict=True)
    ]
    funding = [
        units * price * rate for units, price, rate in zip(held, marks[:-1], rates, strict=True)
    ]
    # Value traded at each price: into every period's position, then out of the last one.
    trades = [
        abs(new - old) * price
        for price, (old, new) in zip(marks, pairwise([0.0, *held, 0.0]), strict=True)
    ]
    trades_by_period = [*trades[:-2], trades[-2] + trades[-1]]

    before, after = [capital], [capital]
    for gain, paid, value in zip(gains, funding, trades_by_period, strict=True):
        before.append(before[-1] + gain)
        after.append(after[-1] + gain - paid - value * (costs.fee + costs.half_spread))

    traded = math.fsum(trades)
    return BacktestResult(
        capital=capital,
        gross_profit=math.fsum(gains),
        fees=traded * costs.fee,
        spread=traded * costs.half_spread,
        funding=math.fsum(funding),
        traded=traded,
        equity_before_costs=tuple(before),
        equity_after_costs=tuple(after),
    )


def sharpe_ratio(equity: Iterable[float], *, periods_per_year: float) -> float:
    """Average profit per period divided by its standard deviation, scaled to one year.

    Uses profit in money, which suits a fixed amount of capital. Cash is assumed to earn
    nothing. The yearly scaling assumes that periods are unrelated.

    Raises ValueError if the profits hardly vary: a standard deviation of a few units in the
    last digit of the largest equity value cannot be told apart from rounding.
    """
    values = _checks.numbers(equity, "equity")
    profits = [end - start for start, end in pairwise(values)]
    if len(profits) < 2:
        raise ValueError("a Sharpe ratio needs at least three equity values")
    periods_per_year = _checks.positive(periods_per_year, "periods_per_year")
    deviation = stdev(profits)
    if deviation <= 8 * math.ulp(max(map(abs, values))):
        raise ValueError("the profits hardly vary, so the Sharpe ratio is undefined")
    return fmean(profits) / deviation * math.sqrt(periods_per_year)


def max_drawdown(equity: Iterable[float]) -> float:
    """Largest fall from an earlier peak, as a share of that peak."""
    values = _checks.numbers(equity, "equity")
    if not values or values[0] <= 0.0:
        raise ValueError("equity must start above 0")
    peak = worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak)
    return worst
