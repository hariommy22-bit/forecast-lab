"""Forecasting models. Every model has fit(history) and forecast(horizon)."""
from __future__ import annotations


class NaiveForecaster:
    """Repeat the last observed value."""

    def fit(self, history):
        if not history:
            raise ValueError("history is empty")
        self.last_ = history[-1]
        return self

    def forecast(self, horizon: int) -> list[float]:
        return [self.last_] * horizon


class SeasonalNaive:
    """Repeat the values observed one season ago."""

    def __init__(self, period: int = 12):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period

    def fit(self, history):
        if len(history) < self.period:
            raise ValueError("history must cover at least one full season")
        self.season_ = list(history[-self.period:])
        return self

    def forecast(self, horizon: int) -> list[float]:
        return [self.season_[i % self.period] for i in range(horizon)]


class MovingAverage:
    """Average of the last ``window`` observations, repeated for every step."""

    def __init__(self, window: int = 3):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window

    def fit(self, history):
        if len(history) < self.window:
            raise ValueError("history is shorter than the window")
        self.level_ = sum(history[-self.window:]) / self.window
        return self

    def forecast(self, horizon: int) -> list[float]:
        return [self.level_] * horizon


class LinearTrend:
    """Ordinary least squares line fitted to time 0, 1, 2, ..."""

    def fit(self, history):
        n = len(history)
        if n < 2:
            raise ValueError("history needs at least 2 points")
        mean_t = (n - 1) / 2
        mean_y = sum(history) / n
        numerator = sum((t - mean_t) * (y - mean_y) for t, y in enumerate(history))
        denominator = sum((t - mean_t) ** 2 for t in range(n))
        self.slope_ = numerator / denominator
        self.intercept_ = mean_y - self.slope_ * mean_t
        self.n_ = n
        return self

    def forecast(self, horizon: int) -> list[float]:
        return [self.intercept_ + self.slope_ * (self.n_ + i) for i in range(horizon)]


class HoltLinear:
    """Holt's linear method: exponentially weighted level and trend."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.1):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        self.alpha, self.beta = alpha, beta

    def fit(self, history):
        if len(history) < 2:
            raise ValueError("history needs at least 2 points")
        level = history[0]
        trend = history[1] - history[0]
        for value in history[1:]:
            previous_level = level
            level = self.alpha * value + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - previous_level) + (1 - self.beta) * trend
        self.level_, self.trend_ = level, trend
        return self

    def forecast(self, horizon: int) -> list[float]:
        return [self.level_ + (i + 1) * self.trend_ for i in range(horizon)]


def get_model(name: str, **params):
    """Create a model by name: naive, seasonal_naive, moving_average, linear_trend, holt."""
    models = {
        "naive": NaiveForecaster,
        "seasonal_naive": SeasonalNaive,
        "moving_average": MovingAverage,
        "linear_trend": LinearTrend,
        "holt": HoltLinear,
    }
    if name not in models:
        raise ValueError(f"unknown model: {name}. Choose from {', '.join(models)}")
    return models[name](**params)
