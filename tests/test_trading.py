"""The replay against a case worked by hand, a second implementation, and rules it must obey."""

import math

import numpy as np
import pytest

from costreplay import BacktestResult, Costs, backtest, max_drawdown, sharpe_ratio

FREE = Costs(fee=0.0, half_spread=0.0)


def replay(prices, positions, *, costs=FREE, funding_rates=None, capital=1000.0) -> BacktestResult:
    if funding_rates is None:
        funding_rates = [0.0] * len(positions)
    return backtest(prices, positions, costs=costs, funding_rates=funding_rates, capital=capital)


def random_market(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 301)))
    return prices, rng.normal(0, 3, 300), rng.normal(0.0003, 0.001, 300)


def test_costs_match_the_case_worked_by_hand() -> None:
    # The case in docs/scores.md: buy 2 at 100, turn to 1 short at 110, close at 99.
    result = replay(
        [100, 110, 99],
        [2, -1],
        costs=Costs(fee=0.01, half_spread=0.005),
        funding_rates=[0.001, 0.002],
    )

    assert result.gross_profit == pytest.approx(31.0)
    assert result.traded == pytest.approx(629.0)
    assert result.fees == pytest.approx(6.29)
    assert result.spread == pytest.approx(3.145)
    assert result.funding == pytest.approx(-0.02)
    assert result.net_profit == pytest.approx(21.585)
    assert result.break_even_cost == pytest.approx(31.02 / 629)
    assert result.equity_before_costs == pytest.approx((1000.0, 1020.0, 1031.0))
    assert result.equity_after_costs == pytest.approx((1000.0, 1016.8, 1021.585))


@pytest.mark.parametrize("seed", range(5))
def test_result_matches_a_second_implementation(seed: int) -> None:
    prices, positions, rates = random_market(seed)
    costs = Costs(fee=0.0007, half_spread=0.0003)
    result = replay(prices, positions, costs=costs, funding_rates=rates, capital=50_000)

    traded = np.sum(np.abs(np.diff(positions, prepend=0, append=0)) * prices)
    assert result.gross_profit == pytest.approx(positions @ np.diff(prices))
    assert result.funding == pytest.approx((positions * rates) @ prices[:-1])
    assert result.fees == pytest.approx(0.0007 * traded)
    assert result.spread == pytest.approx(0.0003 * traded)


@pytest.mark.parametrize("seed", range(5))
def test_profit_equals_the_change_in_account_value(seed: int) -> None:
    prices, positions, rates = random_market(seed)
    result = replay(
        prices, positions, costs=Costs(fee=0.001, half_spread=0.0005), funding_rates=rates
    )

    assert result.equity_before_costs[-1] - 1000 == pytest.approx(result.gross_profit)
    assert result.equity_after_costs[-1] - 1000 == pytest.approx(result.net_profit)


def test_profit_is_zero_at_the_break_even_cost() -> None:
    prices, positions = [100, 104, 103, 109], [1, 0, 1]
    limit = replay(prices, positions, funding_rates=[0.001] * 3).break_even_cost
    at_limit = replay(
        prices,
        positions,
        costs=Costs(fee=limit / 2, half_spread=limit / 2),
        funding_rates=[0.001] * 3,
    )

    assert limit > 0
    assert at_limit.net_profit == pytest.approx(0.0, abs=1e-12)


def test_holding_still_is_charged_only_for_getting_in_and_out() -> None:
    result = replay([100, 101, 102, 103], [1, 1, 1], costs=Costs(fee=0.01, half_spread=0.0))

    assert result.traded == 100 + 103


def test_trading_more_often_costs_more_for_the_same_profit() -> None:
    # A flat price between the two rises, so sitting out does not change the profit.
    prices, costs = [100, 110, 110, 120], Costs(fee=0.01, half_spread=0.0)
    patient = replay(prices, [1, 1, 1], costs=costs)
    busy = replay(prices, [1, 0, 1], costs=costs)

    assert patient.gross_profit == busy.gross_profit
    assert patient.net_profit > busy.net_profit


def test_positive_funding_is_paid_by_longs_and_received_by_shorts() -> None:
    long = replay([100, 100], [1], funding_rates=[0.01])
    short = replay([100, 100], [-1], funding_rates=[0.01])

    assert long.net_profit == pytest.approx(-1.0)
    assert short.net_profit == pytest.approx(1.0)


def test_every_cost_must_be_stated() -> None:
    with pytest.raises(TypeError, match="half_spread"):
        Costs(fee=0.001)
    with pytest.raises(TypeError, match="costs"):
        backtest([1, 2], [1], funding_rates=[0], capital=1)
    with pytest.raises(TypeError, match="funding_rates"):
        backtest([1, 2], [1], costs=FREE, capital=1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"prices": [100]}, "at least two prices"),
        ({"prices": [100, 0]}, "prices must be above 0"),
        ({"prices": [100, -5]}, "prices must be above 0"),
        ({"prices": [100, math.nan]}, r"prices\[1\] is nan, not a finite number"),
        ({"prices": [100, None]}, r"prices\[1\] is None"),
        ({"positions": [math.inf]}, r"positions\[0\] is inf"),
        ({"funding_rates": [None]}, r"funding_rates\[0\] is None"),
        ({"positions": [1, 1]}, "2 prices need 1 positions"),
        ({"funding_rates": []}, "2 prices need 1 positions"),
        ({"capital": 0}, "capital must be a finite number above 0"),
        ({"capital": math.inf}, "capital must be a finite number above 0"),
        ({"capital": math.nan}, "capital must be a finite number above 0"),
        ({"capital": None}, "capital must be a finite number above 0"),
        ({"capital": 10**400}, "capital must be a finite number above 0"),
        ({"prices": [10**400, 100]}, r"prices\[0\] is .*, not a finite number"),
    ],
)
def test_bad_input_is_refused(change, message) -> None:
    good = {"prices": [100, 101], "positions": [1], "funding_rates": [0], "capital": 1}

    with pytest.raises(ValueError, match=message):
        backtest(**{**good, **change}, costs=FREE)


@pytest.mark.parametrize("value", [-0.001, 1.0, math.nan, None, "0.01", 10**400])
def test_costs_must_be_shares(value) -> None:
    with pytest.raises(ValueError, match="fee must be"):
        Costs(fee=value, half_spread=0.0)
    with pytest.raises(ValueError, match="half_spread must be"):
        Costs(fee=0.0, half_spread=value)


def test_no_trades_means_no_break_even_cost() -> None:
    with pytest.raises(ValueError, match="nothing was traded"):
        _ = replay([100, 101], [0]).break_even_cost


def test_sharpe_ratio_matches_a_case_worked_by_hand() -> None:
    # Profits 1, 3, 2: mean 2, standard deviation 1. Four periods a year double it.
    assert sharpe_ratio([10, 11, 14, 16], periods_per_year=4) == pytest.approx(4.0)


def test_sharpe_ratio_matches_numpy() -> None:
    equity = 1000 + np.cumsum(np.random.default_rng(3).normal(0.4, 5, 250))
    profits = np.diff(equity)

    assert sharpe_ratio(equity, periods_per_year=252) == pytest.approx(
        profits.mean() / profits.std(ddof=1) * np.sqrt(252)
    )


@pytest.mark.parametrize(
    "equity",
    [
        [1.0, 2.0, 3.0],
        [1000, 1000.1, 1000.2, 1000.3],  # Equal profits, apart from rounding.
        [1e9, 1e9 + 0.01, 1e9 + 0.02, 1e9 + 0.03],
        [5.0, 5.0, 5.0],
    ],
)
def test_sharpe_ratio_is_refused_when_profits_hardly_vary(equity) -> None:
    with pytest.raises(ValueError, match="hardly vary"):
        sharpe_ratio(equity, periods_per_year=365)


def test_sharpe_ratio_accepts_small_but_real_variation() -> None:
    # Profits 0.001, 0.003, 0.002 on a large account: mean 0.002, standard deviation 0.001.
    equity = [100_000, 100_000.001, 100_000.004, 100_000.006]

    assert sharpe_ratio(equity, periods_per_year=1) == pytest.approx(2.0, rel=1e-6)


def test_sharpe_ratio_accepts_exact_changes_on_a_very_large_account() -> None:
    # Profits 0.5, 1.0, 0.75 are stored exactly: mean 0.75, standard deviation 0.25.
    equity = [1e12, 1e12 + 0.5, 1e12 + 1.5, 1e12 + 2.25]

    assert sharpe_ratio(equity, periods_per_year=1) == pytest.approx(3.0)


@pytest.mark.parametrize("periods", [0, -1, math.inf, math.nan, None, 10**400])
def test_periods_per_year_must_be_finite_and_positive(periods) -> None:
    with pytest.raises(ValueError, match="periods_per_year must be a finite number above 0"):
        sharpe_ratio([100, 111, 102], periods_per_year=periods)


def test_ratios_refuse_missing_values_and_too_few() -> None:
    with pytest.raises(ValueError, match="at least three"):
        sharpe_ratio([1.0, 2.0], periods_per_year=365)
    with pytest.raises(ValueError, match=r"equity\[1\] is nan"):
        sharpe_ratio([1.0, math.nan, 2.0], periods_per_year=365)
    with pytest.raises(ValueError, match=r"equity\[1\] is None"):
        max_drawdown([1.0, None])


def test_max_drawdown_matches_a_case_worked_by_hand() -> None:
    assert max_drawdown([100, 120, 90, 130, 117]) == pytest.approx(0.25)
    assert max_drawdown([100, 110, 120]) == 0.0


def test_max_drawdown_matches_numpy() -> None:
    equity = 1000 + np.cumsum(np.random.default_rng(4).normal(0, 5, 500))
    peaks = np.maximum.accumulate(equity)

    assert max_drawdown(equity) == pytest.approx(np.max((peaks - equity) / peaks))


def test_max_drawdown_needs_a_starting_value() -> None:
    for equity in ([], [0.0, 1.0], [-10.0, 10.0]):
        with pytest.raises(ValueError, match="start above 0"):
            max_drawdown(equity)
