# How each number is calculated

In the formulas, `f` is a forecast from 0 to 1, `o` is the outcome (1 if it happened, 0 if not), `n` is the number of forecasts, and `mean` is the plain average.

Missing values, and numbers that are not finite, are refused everywhere with an error.

The forecast examples use these four forecasts:

| forecast | 0.9 | 0.9 | 0.2 | 0.6 |
|---|---|---|---|---|
| happened | yes | no | no | yes |

## Forecasts

### Brier score

`brier_score = mean((f - o)²)`

The four squared gaps are 0.01, 0.81, 0.04 and 0.16, so the score is 1.02 / 4 = **0.255**. Lower is better. Always saying 50% gives 0.25, so this forecaster would have done better by shrugging.

Brier's paper adds up both sides of the event, which gives twice this number. The halved form is the usual one today, and it is what scikit-learn returns for yes/no events.

Source: Brier (1950). Checked against `sklearn.metrics.brier_score_loss`.

### Log loss

`log_loss = mean(-ln(probability given to what happened))`

The probabilities are 0.9, 0.1, 0.8 and 0.6, so the score is (0.1054 + 2.3026 + 0.2231 + 0.5108) / 4 = **0.785**. It punishes confident mistakes much harder than the Brier score.

If a forecaster gives 0% to something that then happens, the score is infinite. scikit-learn replaces 0 with a tiny number and returns a large finite score instead.

Source: Good (1952), and the logarithmic score in Gneiting and Raftery (2007). Checked against `sklearn.metrics.log_loss`.

### Reliability table and calibration error

Forecasts are grouped into bins of equal width, 10 by default. For each bin the table gives the average forecast, how often the event happened, and the number of forecasts. The left side of the demo chart draws this table.

`calibration_error = sum over bins of (share of forecasts in the bin) × |average forecast - observed rate|`

The bins hold {0.2}, {0.6} and {0.9, 0.9}. Their gaps are 0.2, 0.4 and 0.4, so the error is 0.25 × 0.2 + 0.25 × 0.4 + 0.5 × 0.4 = **0.35**.

The result depends on the number of bins. With few forecasts, even a well calibrated forecaster can get an error above zero, because the observed rates are noisy.

A forecast that lies exactly on the edge between two bins goes into the upper one. scikit-learn puts it into the lower one, so the two can differ for round numbers. With five bins, 0.39, 0.40 and 0.41 are split here as {0.39} and {0.40, 0.41}, and there as {0.39, 0.40} and {0.41}.

Source: the expected calibration error in Naeini, Cooper and Hauskrecht (2015), here with equal-width bins and the probability of "yes". Checked against `sklearn.calibration.calibration_curve`.

### Brier skill score

`brier_skill_score = 1 - (Brier score of the forecast) / (Brier score of the reference)`

Against a reference that always says 50%, the example scores 1 - 0.255 / 0.25 = **-0.02**. 1 is perfect, 0 is no better than the reference, and below 0 is worse.

If the reference made no error at all, there is nothing to compare with. `brier_skill_score` and `score_forecast` then raise an error.

If the reference is the average outcome of the same events, and the events did not all end the same way, this equals R². That average is only known afterwards, so it gives the reference information from the future. `running_base_rate` uses only earlier outcomes and is fairer.

Source: Murphy (1973), and equation 8 in Gneiting and Raftery (2007). Checked against `sklearn.metrics.r2_score`.

### Parts of the Brier score

`brier_score = reliability - resolution + uncertainty + within_bin`

For bin `k` with `n_k` forecasts, average forecast `f_k` and observed rate `o_k`, and with `ō` the observed rate over everything:

| Part | Formula | Example |
|---|---|---|
| reliability | `sum(n_k × (f_k - o_k)²) / n` | (0.04 + 0.16 + 2 × 0.16) / 4 = 0.13 |
| resolution | `sum(n_k × (o_k - ō)²) / n` | (0.25 + 0.25 + 0) / 4 = 0.125 |
| uncertainty | `ō × (1 - ō)` | 0.5 × 0.5 = 0.25 |
| within_bin | `mean((f - f_k)²) - 2 × mean((f - f_k) × (o - o_k))` | 0 |

These add up to 0.13 - 0.125 + 0.25 + 0 = **0.255**, the Brier score.

If all forecasts in each bin are the same, the last part is zero and the first three add up on their own. If they differ, the last part covers the difference. A large value means that the bins hide a lot. A value of zero does not prove the opposite, because its two terms can cancel. For example, take one bin with four forecasts of 0.25, of which one happened, and four of 0.75, of which two happened. The Brier score is 0.25 and the last part is 0.0625 - 0.0625 = 0.

Source: Murphy (1973) for the first three, Stephenson, Coelho and Jolliffe (2008) for the last one.

## Baselines

- `running_base_rate`: `(prior × prior_weight + earlier events that happened) / (prior_weight + earlier events)`. With the defaults this is Laplace's rule of succession, `(1 + happened) / (2 + seen)`.
- `persistence`: the previous forecast.
- `shrink`: `(1 - weight) × f + weight × toward`.

## Backtests

The example buys 2 units at 100, turns to 1 unit short at 110, and closes at 99. The fee is 1%, the half spread 0.5%, and the funding rates are 0.1% and then 0.2%.

| Number | Formula | Example |
|---|---|---|
| gross profit | `sum(units × (next price - price))` | 2 × 10 + (-1) × (-11) = 31 |
| traded | `sum(\|change in units\| × price)`, including the final close | 200 + 330 + 99 = 629 |
| fees | `traded × fee` | 6.29 |
| spread | `traded × half_spread` | 3.145 |
| funding | `sum(units × price × funding rate)` | 0.2 - 0.22 = -0.02 |
| net profit | `gross profit - fees - spread - funding` | **21.585** |
| break-even cost | `(gross profit - funding) / traded` | 4.93% a side |

**Fees and spread.** Both are charged on the value of every buy and every sell. The half spread is the distance between the middle price and the price you get when you trade at once. Real spreads change through the day, and large orders move the price. A single number ignores both.

**Funding.** Perpetual futures have no end date. To keep their price near the asset's price, one side pays the other at regular times. When the rate is positive, long holders pay short holders. The replay charges each period's rate on the value at the start of that period. Source: He, Manela, Ross and von Wachter (2022).

**Sharpe ratio.** `mean(profit per period) / standard deviation(profit per period) × √(periods per year)`, with the sample standard deviation (`n - 1`). It uses profit in money for a fixed amount of capital and treats the return on cash as zero. The yearly scaling assumes that periods are unrelated.

If the profits hardly vary, the ratio is refused with an error. The profits come from subtracting account values, which are rounded in the last digit. A standard deviation of no more than 8 units in the last digit of the largest account value could be nothing but that rounding. For example, an account that goes 1000, 1000.1, 1000.2, 1000.3 makes the same profit each time, and would otherwise get a ratio of about 3 × 10¹³. Source: Sharpe (1994). Checked against NumPy.

**Largest fall.** `max((highest value so far - value) / highest value so far)`. Checked against NumPy.

## Ranges

`bootstrap_interval` estimates how far a result could move if the same kind of days had come up in a different mix. It uses the stationary bootstrap:

1. Build a new series of the same length from runs of the old one. Each run starts at a random place. Run lengths are random, with the average you choose, and a run that passes the end continues at the start.
2. Calculate the result for the new series.
3. Repeat 1,000 times, and report the range that holds the middle 95% of the results.

Several series are always resampled at the same places, so a forecast stays with its outcome.

The demo uses it in two ways:

| | Skill of a forecast | Profit after costs |
|---|---|---|
| Method | ordinary paired bootstrap, which is the stationary bootstrap with runs of 1 | stationary block bootstrap |
| Resampled | the squared errors of the forecast and of the reference, in pairs | the profit of each day after costs |
| Average run | 1 day | 10 days |
| Estimates | the skill over 2,000 such days | the total over 2,000 such days |
| Assumes | days are independent, and all come from the same process | days further apart than a run are nearly independent, and all come from the same process |
| Leaves out | the reference learns from earlier outcomes, but its errors are treated as fixed | that other fees, positions or markets would give other days |

The order of the days makes no difference to a total. Runs matter for another reason: they keep neighbouring days together, so that a good or bad spell is drawn as a whole. In the demo the days are almost independent, so longer or shorter runs change little: the range includes zero for every average run from 1 to 50 days that was tried. With real data you usually do not know, so try several lengths.

These ranges are approximate. They say nothing about a future that behaves differently. The counts over 200 markets are a different kind of evidence: they show how often something happened in this simulation, with these fees.

If the result is infinite or not a number for any new series, there is no range and you get an error. This happens with the log loss of a forecaster who ruled out something that then happened.

Source: Politis and Romano (1994). For independent values it is checked against `scipy.stats.bootstrap`.

## The invented market

The demo makes up everything it uses. These settings, in `demo.py`, decide the result:

| Setting | Value |
|---|---|
| Days | 2,000 |
| Signal | a normal random number each day, independent of other days. It sets the odds of a rise: `1 / (1 + e^(-0.3 × signal))` |
| Forecasts | steady: the true odds. Overconfident: the same formula with 1.2 in place of 0.3 |
| Daily move | the size of a normal random number with a standard deviation of 1%, about 0.8% on average, up or down by the odds above |
| Position | $5,000 when a rise is likelier than not, otherwise nothing, reset each day |
| Fee | 0.10% of every buy and every sale. The table also shows 0.02% and 0.05% |
| Half spread | 0.02% of every buy and every sale |
| Funding | paid by the holder each day, 0.03% on average with a standard deviation of 0.01% |

You can work out the average market from these. The signal is worth about $4,700 before costs. About $5 million is bought and sold, because the position opens or closes on about half of the days. The costs come to about $7,500 with a fee of 0.10%, and about $5,000 with a fee of 0.05%. So the average market loses about $2,800 at 0.10% and about $300 at 0.05%. Single markets vary by thousands of dollars around that, which is why 80 of 200 still make money at 0.05%.

A fee of 0.10% is on the high side for futures. The demo uses it because the effect is easy to see.

In the table of forecasts, "right side" counts a forecast of exactly 50% as "no rise". The base rate starts at 50% and returns to it now and then, so this affects its number a little.

## Sources

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3. [doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2)
- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- Good, I. J. (1952). Rational decisions. *Journal of the Royal Statistical Society, Series B*, 14(1), 107–114. [doi:10.1111/j.2517-6161.1952.tb00104.x](https://doi.org/10.1111/j.2517-6161.1952.tb00104.x)
- He, S., Manela, A., Ross, O. and von Wachter, V. (2022). Fundamentals of perpetual futures. [arXiv:2212.06888](https://arxiv.org/abs/2212.06888)
- Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12(4), 595–600. [doi:10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2](https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2)
- Naeini, M. P., Cooper, G. F. and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 29(1). [doi:10.1609/aaai.v29i1.9602](https://doi.org/10.1609/aaai.v29i1.9602)
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313. [doi:10.1080/01621459.1994.10476870](https://doi.org/10.1080/01621459.1994.10476870)
- Sharpe, W. F. (1994). The Sharpe ratio. *Journal of Portfolio Management*, 21(1), 49–58. [doi:10.3905/jpm.1994.409501](https://doi.org/10.3905/jpm.1994.409501)
- Stephenson, D. B., Coelho, C. A. S. and Jolliffe, I. T. (2008). Two extra components in the Brier score decomposition. *Weather and Forecasting*, 23(4), 752–757. [doi:10.1175/2007WAF2006116.1](https://doi.org/10.1175/2007WAF2006116.1)
