"""Rolling-origin backtesting: train on the past, score on the next horizon."""
from __future__ import annotations

from .metrics import mae, mape, rmse, smape
from .models import get_model


def rolling_origin_splits(n: int, horizon: int, folds: int) -> list[tuple[int, int]]:
    """Return (train_end, test_end) index pairs, oldest window first."""
    if horizon < 1 or folds < 1:
        raise ValueError("horizon and folds must be >= 1")
    if n - horizon * folds < 2:
        raise ValueError("series is too short for this horizon and fold count")
    return [(n - horizon * (folds - i), n - horizon * (folds - i - 1)) for i in range(folds)]


def backtest(history: list[float], model_name: str = "holt", horizon: int = 6, folds: int = 4, **params) -> dict:
    """Evaluate one model over ``folds`` rolling windows of length ``horizon``."""
    actual: list[float] = []
    predicted: list[float] = []
    for train_end, test_end in rolling_origin_splits(len(history), horizon, folds):
        model = get_model(model_name, **params).fit(history[:train_end])
        predicted.extend(model.forecast(test_end - train_end))
        actual.extend(history[train_end:test_end])
    return {
        "model": model_name,
        "horizon": horizon,
        "folds": folds,
        "actual": actual,
        "predicted": predicted,
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "smape": smape(actual, predicted),
    }
