"""Score probability forecasts, and see what is left of a backtest after costs.

Two rules shape the interface. A forecast is scored against a reference, and a profit is
reported with its costs. Both are required arguments.
"""

from .baselines import persistence, running_base_rate, shrink
from .forecasts import (
    BrierParts,
    ForecastScore,
    ReliabilityBin,
    brier_parts,
    brier_score,
    brier_skill_score,
    calibration_error,
    log_loss,
    reliability_table,
    score_forecast,
)
from .intervals import Interval, bootstrap_interval
from .trading import BacktestResult, Costs, backtest, max_drawdown, sharpe_ratio

__all__ = [
    "BacktestResult",
    "BrierParts",
    "Costs",
    "ForecastScore",
    "Interval",
    "ReliabilityBin",
    "backtest",
    "bootstrap_interval",
    "brier_parts",
    "brier_score",
    "brier_skill_score",
    "calibration_error",
    "log_loss",
    "max_drawdown",
    "persistence",
    "reliability_table",
    "running_base_rate",
    "score_forecast",
    "sharpe_ratio",
    "shrink",
]
