"""Forecast error metrics. Lower is better for all of them."""
from __future__ import annotations

import math


def _check(actual, predicted) -> None:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    if not actual:
        raise ValueError("inputs must not be empty")


def mae(actual, predicted) -> float:
    """Mean absolute error."""
    _check(actual, predicted)
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def rmse(actual, predicted) -> float:
    """Root mean squared error."""
    _check(actual, predicted)
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error as a percentage. Skips zero actuals."""
    _check(actual, predicted)
    errors = [abs(a - p) / abs(a) for a, p in zip(actual, predicted) if a != 0]
    if not errors:
        return float("nan")
    return 100.0 * sum(errors) / len(errors)


def smape(actual, predicted) -> float:
    """Symmetric mean absolute percentage error as a percentage."""
    _check(actual, predicted)
    terms = []
    for a, p in zip(actual, predicted):
        denominator = abs(a) + abs(p)
        terms.append(0.0 if denominator == 0 else 2.0 * abs(a - p) / denominator)
    return 100.0 * sum(terms) / len(terms)
