"""forecast-lab: time series forecasting and rolling-origin backtesting."""

from .backtest import backtest, rolling_origin_splits
from .metrics import mae, mape, rmse, smape
from .models import (
    HoltLinear,
    LinearTrend,
    MovingAverage,
    NaiveForecaster,
    SeasonalNaive,
    get_model,
)

__all__ = [
    "HoltLinear",
    "LinearTrend",
    "MovingAverage",
    "NaiveForecaster",
    "SeasonalNaive",
    "backtest",
    "get_model",
    "mae",
    "mape",
    "rmse",
    "rolling_origin_splits",
    "smape",
]
__version__ = "1.0.0"
