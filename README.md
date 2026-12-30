# forecast-lab

![CI](https://github.com/hariommy22-bit/forecast-lab/actions/workflows/ci.yml/badge.svg)

Time series forecasting and rolling-origin backtesting in pure Python. Five
baseline models, four error metrics, one small command line. No dependencies.

## Models

| Name | Idea |
| --- | --- |
| `naive` | Repeat the last value |
| `seasonal_naive` | Repeat the last season (`--period`, default 12) |
| `moving_average` | Average the last `window` values |
| `linear_trend` | Least squares line, extrapolated |
| `holt` | Holt's linear method with level and trend smoothing |

## Metrics

MAE, RMSE, MAPE and sMAPE. Lower is better.

## Quickstart

Requires Python 3.10 or newer. Nothing to install.

```bash
# Compare all models with 4 rolling windows of 6 months each
python -m forecast backtest data/monthly_sales.csv --horizon 6 --folds 4 --period 12

# Forecast the next 6 months and draw a chart
python -m forecast forecast data/monthly_sales.csv --model holt --horizon 6 \
    --out out/forecast.csv --chart out/forecast.svg
```

The backtest command prints a markdown table sorted by MAE and names the best model.
On the sample data, `linear_trend` has the lowest MAE (17.16), followed by `naive` (20.30).
The forecast command writes a CSV and an optional self-contained SVG line chart.

## Input format

Any CSV with a label column and a numeric value column:

```csv
month,value
2021-01,108.4
2021-02,139.2
...
```

## Use it as a library

```python
from forecast import backtest, get_model

model = get_model("holt").fit(history)
print(model.forecast(6))

results = backtest(history, "seasonal_naive", horizon=6, folds=4, period=12)
print(results["mae"], results["smape"])
```

## Project layout

```
forecast/
  models.py     naive, seasonal naive, moving average, linear trend, Holt
  metrics.py    MAE, RMSE, MAPE, sMAPE
  backtest.py   rolling-origin splits and evaluation
  chart.py      inline SVG line chart (history + forecast)
  cli.py        command line interface
data/           monthly sales sample (48 months, trend + seasonality + noise)
tests/          unit tests
```

## License

MIT
