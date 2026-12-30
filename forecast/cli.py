"""Command line interface: python -m forecast <backtest|forecast> data.csv."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .backtest import backtest
from .chart import line_chart_svg
from .models import get_model

MODELS = ["naive", "seasonal_naive", "moving_average", "linear_trend", "holt"]


def read_series(path: str | Path) -> tuple[list[str], list[float]]:
    """Read a two-column CSV (label, value). The value column is named 'value' or is the second column."""
    labels: list[str] = []
    values: list[float] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"{path}: expected a header with at least two columns")
        value_index = 1
        for i, name in enumerate(header):
            if name.strip().lower() == "value":
                value_index = i
                break
        for line_no, row in enumerate(reader, start=2):
            if not row or not any(cell.strip() for cell in row):
                continue
            try:
                values.append(float(row[value_index]))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid number") from exc
            labels.append(row[0])
    if not values:
        raise ValueError(f"{path}: no data rows")
    return labels, values


def cmd_backtest(args) -> int:
    names = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        print(f"error: unknown model(s): {', '.join(unknown)}. Choose from {', '.join(MODELS)}")
        return 2
    try:
        _, values = read_series(args.data)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2

    results = []
    for name in names:
        params = {}
        if name == "seasonal_naive":
            params["period"] = args.period
        try:
            results.append(backtest(values, name, horizon=args.horizon, folds=args.folds, **params))
        except ValueError as exc:
            print(f"error: {name}: {exc}")
            return 2
    results.sort(key=lambda row: row["mae"])
    print(f"Rolling-origin backtest: horizon={args.horizon}, folds={args.folds}, points={len(values)}")
    print()
    print("| model | MAE | RMSE | MAPE % | sMAPE % |")
    print("| --- | --- | --- | --- | --- |")
    for row in results:
        mape_text = "n/a" if row["mape"] != row["mape"] else f"{row['mape']:.2f}"
        print(f"| {row['model']} | {row['mae']:.2f} | {row['rmse']:.2f} | {mape_text} | {row['smape']:.2f} |")
    print()
    print(f"Best model by MAE: {results[0]['model']}")
    return 0


def cmd_forecast(args) -> int:
    if args.model not in MODELS:
        print(f"error: unknown model: {args.model}. Choose from {', '.join(MODELS)}")
        return 2
    try:
        labels, values = read_series(args.data)
        params = {"period": args.period} if args.model == "seasonal_naive" else {}
        model = get_model(args.model, **params).fit(values)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    forecast = [round(value, 2) for value in model.forecast(args.horizon)]

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "forecast"])
        for step, value in enumerate(forecast, start=1):
            writer.writerow([step, value])
    print(f"Forecast ({args.model}, {args.horizon} steps): {', '.join(f'{v:.2f}' for v in forecast)}")
    print(f"Written to {output}")

    if args.chart:
        chart_path = Path(args.chart)
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        chart_path.write_text(line_chart_svg(values, forecast, title=f"{args.model} forecast"), encoding="utf-8")
        print(f"Chart written to {chart_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecast", description="Time series forecasting and backtesting.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backtest", help="Compare models with rolling-origin backtests.")
    p.add_argument("data", help="CSV file with a label column and a value column.")
    p.add_argument("--horizon", type=int, default=6, help="Forecast length per fold (default: 6).")
    p.add_argument("--folds", type=int, default=4, help="Number of rolling windows (default: 4).")
    p.add_argument("--period", type=int, default=12, help="Season length for seasonal_naive (default: 12).")
    p.add_argument("--models", default=",".join(MODELS), help="Comma-separated model names.")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("forecast", help="Fit one model and write future values.")
    p.add_argument("data", help="CSV file with a label column and a value column.")
    p.add_argument("--model", default="holt", help="Model name (default: holt).")
    p.add_argument("--horizon", type=int, default=6, help="Number of future steps (default: 6).")
    p.add_argument("--period", type=int, default=12, help="Season length for seasonal_naive (default: 12).")
    p.add_argument("--out", default="out/forecast.csv", help="Output CSV file.")
    p.add_argument("--chart", default="", help="Optional SVG chart output path.")
    p.set_defaults(func=cmd_forecast)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
