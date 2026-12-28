# costreplay

A small Python library that answers two questions. When a forecast says 80%, does it happen about 80% of the time? And when a trading idea makes money on past prices (a backtest), what is left after the costs?

**Status:** Finished. It is small and complete. It gets fixes, not new features.

It exists to show two things:

- **A forecast that looks good can be badly calibrated**: its percentages do not match what happens. It can be right more often than not and still score worse than a simple average, because it is far too sure of itself.
- **Costs can decide the result.** The same trades can end with a profit or a loss, depending on the fee.

It is for people who make or judge forecasts, and for people learning how backtests go wrong. It has no dependencies and every example uses invented data.

> For research and education only. Examples use simulated data. No investment, trading or tax advice, trade recommendations, or guarantee of returns. Backtests are sensitive to assumptions and do not predict future performance.

## See it

![Two charts from simulated data. Left: the steady forecast follows the line of good calibration, the overconfident one is much flatter. Right: an account of $10,000 ends at about $15,600 without costs, $10,600 with a 0.05% fee and $8,000 with a 0.10% fee.](docs/demo.svg)

**Left: too sure.** Both forecasters pick the same side every day and are right 57% of the time. When the overconfident one gave a rise a chance of 80% or more, the price rose on only 61% of those days.

**Right: the costs.** The same trades turn $10,000 into $15,603 before costs, $10,553 after costs with a 0.05% fee, and $7,963 after costs with a 0.10% fee. The market is invented.

## Install

You need Git and Python 3.11 or newer. It is not on PyPI, so get a copy first:

```sh
git clone https://github.com/GridWork-dev/costreplay.git
cd costreplay
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m costreplay
```

The last line runs the demo and writes `demo.svg` into this folder.

- **Python version:** `python3 --version` shows yours. On a Mac, Apple's own `python3` is version 3.9, which is too old. Install a newer one and name it in the third line, for example `python3.14 -m venv .venv`.
- **On Windows:** use `py -m venv .venv` and `.venv\Scripts\activate` for the third and fourth line.
- The automatic checks run on Linux with Python 3.11, 3.14 and 3.15.

## The full output

The demo invents a market, scores two forecasters, trades on their calls, prints this and draws the chart above.

<details>
<summary>Show what it prints</summary>

```text
Simulated data only: 2,000 invented days, seed 0.

1. TWO FORECASTS: will the price rise tomorrow?

The price moves 0.8% a day on average. A signal shifts the odds a little:
the likelier side wins about 56% of days.

                  right side    Brier  log loss  calibration error    skill
base rate so far       48.1%   0.2509    0.6949              0.030   +0.000
steady                 57.1%   0.2424    0.6778              0.013   +0.034
overconfident          57.1%   0.2641    0.7432              0.131   -0.053

Right side: a forecast of exactly 50% counts as 'no rise'.
Skill compares Brier scores with the base rate: above 0 is better, below 0 is worse.
95% ranges for skill, from a paired bootstrap of single days:
  steady        +0.020 to +0.046
  overconfident -0.096 to -0.015

Both forecasts always pick the same side. Only the confidence differs. On 231 days
the overconfident one said 80% or more (87% on average). The price rose on 61% of them.

2. TRADE ON THEM: what do costs leave?

The result depends on these assumptions, and all of them are invented:
  - The account starts with $10,000. When a rise is likelier than not, it holds
    $5,000 of the asset for the day. Otherwise it holds nothing.
  - The position is reset to $5,000 each day, so it trades a little even when it stays.
  - The asset is a perpetual future. Holding it costs funding, on average 0.03% a day.
  - Each buy and each sale costs a 0.10% fee, which is on the high side, and 0.02%
    for the spread.
  - In 2,000 days this buys and sells $5,181,209 in total.

  profit before costs            +$5,603
  fees, 0.10% a side             -$5,181
  half spread, 0.02% a side      -$1,036
  funding                        -$1,422
  profit after costs             -$2,037
    95% range                    -$5,064 to +$1,292  (block bootstrap, runs of about 10 days)
  Sharpe ratio, yearly              1.51 before costs, -0.55 after
  largest fall from a peak            5% before costs, 29% after

Costs decide it. The same trades at other fees, with the same spread and funding:

  fee a side    this market    invented markets with a profit
       0.02%        +$2,108                        152 of 200
       0.05%          +$553                         80 of 200
       0.10%        -$2,037                          4 of 200

In this market the trades break even when fee and spread together cost 0.081% a side.

Chart: demo.svg
```

</details>

**The forecasts.** The steady forecaster reports the odds that the simulation really uses. The overconfident one sees the same signal and exaggerates it. They pick the same side every day, so counting right answers cannot tell them apart. The Brier score can.

**The trades.** The simulation makes the signal useful on purpose. Whether it is worth trading depends on the costs. With a 0.10% fee this market ends with a loss of $2,037. With a 0.05% fee and everything else the same, it ends slightly up, by $553. The loss is not a discovery. It follows from the settings, which are listed in [docs/scores.md](docs/scores.md#the-invented-market).

**One market or many.** Over seeds 0 to 199, the steady forecast beat the base rate 200 times and the overconfident one lost to it 200 times. The trades made money before costs in all 200 markets. After costs, 4 were still in profit with a 0.10% fee and 80 with a 0.05% fee. This describes the invented markets only. Try your own with `--seed 7`.

**The 95% ranges.** They show how far a result could move if the same kind of days had come up in a different mix. In this market the range for the profit after costs goes from a clear loss to a small gain, so 2,000 days do not settle the question. [How the ranges are made, and what they assume](docs/scores.md#ranges).

Each dollar figure is rounded on its own, so a column can miss its total by $1.

## Use it in your own code

```python
from costreplay import Costs, backtest, running_base_rate, score_forecast

rained = [1, 0, 1, 1, 0, 1, 0, 1]
forecast = [0.8, 0.3, 0.6, 0.9, 0.4, 0.7, 0.2, 0.6]

score = score_forecast(forecast, rained, reference=running_base_rate(rained))
print(f"Brier score {score.brier:.3f}, skill {score.skill:+.2f}")  # Brier score 0.094, skill +0.68

trades = backtest(
    prices=[100, 102, 101, 105],
    positions=[1, 0, 1],  # units held until the next price
    costs=Costs(fee=0.001, half_spread=0.0005),
    funding_rates=[0, 0, 0],
    capital=1_000,
)
print(f"before {trades.gross_profit:.2f}, after {trades.net_profit:.2f}")  # before 6.00, after 5.39
```

Two things are required on purpose. `score_forecast` needs a `reference`, because a score means little until you know what a simple forecast would have scored. `backtest` needs every cost, because a cost you forgot should be an error and not a zero.

| To do this | Use |
|---|---|
| Score a forecast | `score_forecast`, or one at a time: `brier_score`, `log_loss`, `calibration_error`, `brier_skill_score`, `brier_parts`, `reliability_table` |
| Get a simple forecast to beat | `running_base_rate`, `persistence` |
| Tone down an overconfident forecast | `shrink` |
| Replay trades with costs | `backtest`, `Costs`, `sharpe_ratio`, `max_drawdown` |
| See how much a result could move | `bootstrap_interval` |

Lists, NumPy arrays and pandas columns all work as input. Missing values are refused with an error that says where they are. [docs/scores.md](docs/scores.md) gives the formula and the source for each number, with an example worked by hand.

## What it does not do

- It does not fetch prices, connect to an exchange or place orders. You bring your own data and the right to use it.
- It only scores yes/no events, not several outcomes or ranges.
- It does not choose trades. You pass in the positions, and it cannot tell if they used information from the future.
- It does not model price impact, partial fills, margin calls, borrowing, interest or tax. Real costs are usually higher.
- It does not correct for how many ideas you tried before the one that worked. The best of a hundred backtests will look good by luck.

## Use something else when

- **You already have a machine learning project.** [scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html) has the Brier score, log loss and calibration curves, handles several classes, and can also repair calibration.
- **You check scientific forecasts.** [scores](https://scores.readthedocs.io/) has many more scores, works with maps and other data in several dimensions, and handles missing data.
- **You want to test a trading strategy.** [Backtesting.py](https://kernc.github.io/backtesting.py/) simulates orders from strategy rules, with commission, spread and margin, and draws interactive charts.

This library fits when you already have the forecasts or positions, and want a short, readable calculation with a fair baseline and with funding included.

## Work on it

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

The tests compare every score with a case worked by hand, and with scikit-learn, SciPy or NumPy where they have the same thing. They also check that the output, chart, example and counts above are what the code really produces.

## About

AI agents wrote most of the code, under my direction.

Built between August and December 2026. This public repository starts from a clean snapshot.

[MIT licence](LICENSE), copyright GridWork.
