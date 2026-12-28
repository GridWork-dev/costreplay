"""The demo: score two forecasters, then trade on their calls, all on invented data."""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

from . import _chart
from .baselines import running_base_rate
from .forecasts import ForecastScore, reliability_table, score_forecast
from .intervals import Interval, bootstrap_interval
from .trading import BacktestResult, Costs, backtest, max_drawdown, sharpe_ratio

DAYS = 2_000
DAYS_PER_YEAR = 365
MARKETS = 200
SIGNAL = 0.3
"""How much the daily signal moves the odds. At 0.3 the likelier side wins about 56% of days."""
EXAGGERATION = 4.0
"""How far the overconfident forecaster stretches the same signal."""
DAILY_MOVE = 0.01
"""Scale of the daily price move. The average size of a move is 0.8 times this."""
CAPITAL = 10_000.0
STAKE = 5_000.0
FEE = 0.001
FEES = (0.0002, 0.0005, FEE)
HALF_SPREAD = 0.0002
FUNDING_RATE = 0.0003
RUN_LENGTH = 10


@dataclass(frozen=True, slots=True)
class Simulation:
    """An invented price, and two forecasts of whether it rises the next day."""

    prices: list[float]
    went_up: list[bool]
    funding_rates: list[float]
    steady: list[float]
    overconfident: list[float]


@dataclass(frozen=True, slots=True)
class Results:
    """One simulation with its forecasts scored and its trades replayed at every fee."""

    simulation: Simulation
    forecasts: dict[str, list[float]]
    scores: dict[str, ForecastScore]
    trades: dict[float, BacktestResult]


def simulate(seed: int, days: int = DAYS) -> Simulation:
    """Invent a market in which a daily signal really does shift the odds.

    The steady forecaster reports the true odds. The overconfident one sees the same
    signal, picks the same side, and exaggerates how sure it is.
    """
    rng = random.Random(seed)
    simulation = Simulation([100.0], [], [], [], [])
    for _ in range(days):
        signal = SIGNAL * rng.gauss(0.0, 1.0)
        chance_of_rise = _logistic(signal)
        rises = rng.random() < chance_of_rise
        move = abs(rng.gauss(0.0, DAILY_MOVE))
        simulation.prices.append(simulation.prices[-1] * (1.0 + (move if rises else -move)))
        simulation.went_up.append(rises)
        simulation.funding_rates.append(rng.gauss(FUNDING_RATE, FUNDING_RATE / 3))
        simulation.steady.append(chance_of_rise)
        simulation.overconfident.append(_logistic(EXAGGERATION * signal))
    return simulation


def trade(simulation: Simulation, fee: float) -> BacktestResult:
    """Hold ``STAKE`` dollars of the asset on every day when a rise is likelier than not."""
    return backtest(
        simulation.prices,
        [
            STAKE / price if chance > 0.5 else 0.0
            for price, chance in zip(simulation.prices[:-1], simulation.steady, strict=True)
        ],
        costs=Costs(fee=fee, half_spread=HALF_SPREAD),
        funding_rates=simulation.funding_rates,
        capital=CAPITAL,
    )


def run(seed: int) -> Results:
    """Score both forecasters in one invented market, and replay the trades at every fee."""
    sim = simulate(seed)
    base_rate = running_base_rate(sim.went_up)
    forecasts = {
        "base rate so far": base_rate,
        "steady": sim.steady,
        "overconfident": sim.overconfident,
    }
    return Results(
        simulation=sim,
        forecasts=forecasts,
        scores={
            name: score_forecast(said, sim.went_up, reference=base_rate)
            for name, said in forecasts.items()
        },
        trades={fee: trade(sim, fee) for fee in FEES},
    )


@cache
def markets_in_profit() -> Mapping[float, int]:
    """For each fee, count how many of the markets with seeds 0 to 199 end with a profit.

    A market ends with a profit if its trades can bear a higher cost than they are charged.
    """
    limits = [trade(simulate(seed), FEE).break_even_cost for seed in range(MARKETS)]
    return {fee: sum(limit > fee + HALF_SPREAD for limit in limits) for fee in FEES}


def report(results: Results, seed: int) -> str:
    """Return the text that the demo prints."""
    return "\n".join(
        [
            f"Simulated data only: {DAYS:,} invented days, seed {seed}.",
            "",
            *_forecast_lines(results),
            "",
            *_trading_lines(results),
        ]
    )


def chart(results: Results) -> str:
    """Return the demo chart as SVG text."""
    sim, trades = results.simulation, results.trades
    return _chart.draw(
        reliability={
            "steady": reliability_table(sim.steady, sim.went_up),
            "overconfident": reliability_table(sim.overconfident, sim.went_up),
        },
        equity={
            "no costs": trades[FEE].equity_before_costs,
            "0.05% fee": trades[0.0005].equity_after_costs,
            "0.10% fee": trades[FEE].equity_after_costs,
        },
        note=(
            f"Simulated data, {DAYS:,} days. Left: larger dots stand for more days. "
            f"Right: both fees come on top of {HALF_SPREAD:.2%} half spread a side "
            f"and {FUNDING_RATE:.2%} average daily funding."
        ),
    )


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the demo from the command line."""
    parser = argparse.ArgumentParser(prog=f"python -m {__package__}", description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="invent a different market")
    parser.add_argument(
        "--chart", type=Path, default=Path("demo.svg"), help="where to write the chart"
    )
    options = parser.parse_args(arguments)
    results = run(options.seed)
    print(report(results, options.seed))
    options.chart.write_text(chart(results), encoding="utf-8", newline="\n")
    print(f"\nChart: {options.chart}")


def _forecast_lines(results: Results) -> list[str]:
    sim = results.simulation
    lines = [
        "1. TWO FORECASTS: will the price rise tomorrow?",
        "",
        f"The price moves {0.8 * DAILY_MOVE:.1%} a day on average. A signal shifts the odds "
        "a little:",
        "the likelier side wins about 56% of days.",
        "",
        f"{'':18}{'right side':>10}{'Brier':>9}{'log loss':>10}"
        f"{'calibration error':>19}{'skill':>9}",
    ]
    for name, score in results.scores.items():
        right = sum(
            (p > 0.5) == rose for p, rose in zip(results.forecasts[name], sim.went_up, strict=True)
        )
        lines.append(
            f"{name:18}{right / score.count:>10.1%}{score.brier:>9.4f}{score.log_loss:>10.4f}"
            f"{score.calibration_error:>19.3f}{score.skill:>+9.3f}"
        )
    lines += [
        "",
        "Right side: a forecast of exactly 50% counts as 'no rise'.",
        "Skill compares Brier scores with the base rate: above 0 is better, below 0 is worse.",
        "95% ranges for skill, from a paired bootstrap of single days:",
    ]
    base_rate, *others = results.forecasts
    for name in others:
        skill = _skill_interval(results.forecasts[name], sim.went_up, results.forecasts[base_rate])
        lines.append(f"  {name:14}{skill.low:+.3f} to {skill.high:+.3f}")
    top = reliability_table(sim.overconfident, sim.went_up, bins=5)[-1]
    lines += [
        "",
        "Both forecasts always pick the same side. Only the confidence differs. "
        f"On {top.count} days",
        f"the overconfident one said 80% or more ({top.mean_forecast:.0%} on average). "
        f"The price rose on {top.observed_rate:.0%} of them.",
    ]
    return lines


def _trading_lines(results: Results) -> list[str]:
    trades = results.trades[FEE]
    before, after = trades.equity_before_costs, trades.equity_after_costs
    daily = [end - start for start, end in pairwise(after)]
    total = bootstrap_interval(math.fsum, daily, block_length=RUN_LENGTH)
    sharpe = [sharpe_ratio(curve, periods_per_year=DAYS_PER_YEAR) for curve in (before, after)]
    falls = [max_drawdown(curve) for curve in (before, after)]
    return [
        "2. TRADE ON THEM: what do costs leave?",
        "",
        "The result depends on these assumptions, and all of them are invented:",
        f"  - The account starts with ${CAPITAL:,.0f}. When a rise is likelier than not, it holds",
        f"    ${STAKE:,.0f} of the asset for the day. Otherwise it holds nothing.",
        f"  - The position is reset to ${STAKE:,.0f} each day, so it trades a little even "
        "when it stays.",
        "  - The asset is a perpetual future. Holding it costs funding, on average "
        f"{FUNDING_RATE:.2%} a day.",
        f"  - Each buy and each sale costs a {FEE:.2%} fee, which is on the high side, and "
        f"{HALF_SPREAD:.2%}",
        "    for the spread.",
        f"  - In {DAYS:,} days this buys and sells ${trades.traded:,.0f} in total.",
        "",
        f"  {'profit before costs':28}{_money(trades.gross_profit):>10}",
        f"  {f'fees, {FEE:.2%} a side':28}{_money(-trades.fees):>10}",
        f"  {f'half spread, {HALF_SPREAD:.2%} a side':28}{_money(-trades.spread):>10}",
        f"  {'funding':28}{_money(-trades.funding):>10}",
        f"  {'profit after costs':28}{_money(trades.net_profit):>10}",
        f"  {'  95% range':28}{_money(total.low):>10} to {_money(total.high)}"
        f"  (block bootstrap, runs of about {RUN_LENGTH} days)",
        f"  {'Sharpe ratio, yearly':28}{sharpe[0]:>10.2f} before costs, {sharpe[1]:.2f} after",
        f"  {'largest fall from a peak':28}{falls[0]:>10.0%} before costs, {falls[1]:.0%} after",
        "",
        "Costs decide it. The same trades at other fees, with the same spread and funding:",
        "",
        f"  {'fee a side':>10}{'this market':>15}{'invented markets with a profit':>34}",
        *(
            f"  {fee:>10.2%}{_money(results.trades[fee].net_profit):>15}"
            f"{f'{count} of {MARKETS}':>34}"
            for fee, count in markets_in_profit().items()
        ),
        "",
        f"In this market the trades break even when fee and spread together cost "
        f"{trades.break_even_cost:.3%} a side.",
    ]


def _skill_interval(
    forecasts: Sequence[float], outcomes: Sequence[bool], reference: Sequence[float]
) -> Interval:
    """Interval for Brier skill. Resampling the squared errors avoids rescoring each time."""
    errors, reference_errors = (
        [(p - o) ** 2 for p, o in zip(said, outcomes, strict=True)]
        for said in (forecasts, reference)
    )
    return bootstrap_interval(
        lambda own, other: 1.0 - math.fsum(own) / math.fsum(other),
        errors,
        reference_errors,
        block_length=1,
    )


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _money(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.0f}"
