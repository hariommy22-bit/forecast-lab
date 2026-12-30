import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forecast.backtest import backtest, rolling_origin_splits
from forecast.chart import line_chart_svg
from forecast.cli import main, read_series
from forecast.metrics import mae, mape, rmse, smape
from forecast.models import (
    HoltLinear,
    LinearTrend,
    MovingAverage,
    NaiveForecaster,
    SeasonalNaive,
    get_model,
)


class MetricsTest(unittest.TestCase):
    def test_errors(self):
        self.assertAlmostEqual(mae([1, 2, 3], [1, 2, 5]), 2 / 3)
        self.assertAlmostEqual(rmse([0, 0], [3, 4]), 12.5 ** 0.5)
        self.assertAlmostEqual(mape([100, 200], [110, 180]), 10.0)
        self.assertAlmostEqual(smape([100, 100], [110, 90]), 100 * (2 * 10 / 210 + 2 * 10 / 190) / 2)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            mae([1, 2], [1])


class ModelTest(unittest.TestCase):
    def test_naive_and_seasonal_naive(self):
        self.assertEqual(NaiveForecaster().fit([1, 2, 3]).forecast(3), [3, 3, 3])
        model = SeasonalNaive(period=4).fit([10, 20, 30, 40, 11, 21, 31, 41])
        self.assertEqual(model.forecast(5), [11, 21, 31, 41, 11])

    def test_moving_average(self):
        self.assertEqual(MovingAverage(window=3).fit([1, 2, 3, 4]).forecast(2), [3.0, 3.0])

    def test_linear_trend_extrapolates_exactly(self):
        history = [2 * t + 5 for t in range(10)]
        forecast = LinearTrend().fit(history).forecast(3)
        for step, value in enumerate(forecast, start=1):
            self.assertAlmostEqual(value, 2 * (9 + step) + 5)

    def test_holt_tracks_a_line(self):
        history = [10 + 3 * t for t in range(20)]
        forecast = HoltLinear(alpha=0.8, beta=0.5).fit(history).forecast(3)
        self.assertAlmostEqual(forecast[0], 70.0, delta=1.0)
        self.assertGreater(forecast[2], forecast[0])

    def test_get_model_validation(self):
        self.assertIsInstance(get_model("holt"), HoltLinear)
        with self.assertRaises(ValueError):
            get_model("prophet")
        with self.assertRaises(ValueError):
            SeasonalNaive(period=12).fit([1, 2, 3])


class BacktestTest(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(rolling_origin_splits(20, 5, 2), [(10, 15), (15, 20)])
        with self.assertRaises(ValueError):
            rolling_origin_splits(5, 5, 2)

    def test_seasonal_naive_beats_naive_on_seasonal_data(self):
        season = [100.0, 120.0, 140.0, 130.0, 90.0, 110.0] * 2
        series = season * 5
        naive = backtest(series, "naive", horizon=6, folds=3)
        seasonal = backtest(series, "seasonal_naive", horizon=6, folds=3, period=12)
        self.assertEqual(len(seasonal["predicted"]), 18)
        self.assertAlmostEqual(seasonal["mae"], 0.0)
        self.assertGreater(naive["mae"], 0.0)

    def test_backtest_keys(self):
        series = [float(t) for t in range(24)]
        result = backtest(series, "linear_trend", horizon=4, folds=2)
        for key in ("model", "horizon", "folds", "actual", "predicted", "mae", "rmse", "mape", "smape"):
            self.assertIn(key, result)


class CliTest(unittest.TestCase):
    SAMPLE = Path(__file__).resolve().parents[1] / "data" / "monthly_sales.csv"

    def test_read_sample(self):
        labels, values = read_series(self.SAMPLE)
        self.assertEqual(len(labels), len(values))
        self.assertEqual(len(values), 48)

    def test_backtest_command(self):
        self.assertEqual(main(["backtest", str(self.SAMPLE), "--horizon", "6", "--folds", "4", "--period", "12"]), 0)

    def test_forecast_command_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "forecast.csv"
            chart = Path(tmp) / "chart.svg"
            self.assertEqual(main(["forecast", str(self.SAMPLE), "--model", "holt", "--horizon", "6",
                                   "--out", str(out), "--chart", str(chart)]), 0)
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines[0], "step,forecast")
            self.assertEqual(len(lines), 7)
            self.assertIn("<svg", chart.read_text(encoding="utf-8"))

    def test_errors(self):
        self.assertEqual(main(["backtest", "missing.csv"]), 2)
        self.assertEqual(main(["forecast", str(self.SAMPLE), "--model", "unknown"]), 2)

    def test_chart_helper(self):
        self.assertIn("<polyline", line_chart_svg([1, 2, 3], [4, 5]))
        self.assertEqual(line_chart_svg([], []), "")


if __name__ == "__main__":
    unittest.main()
