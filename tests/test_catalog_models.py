"""Model katalog 2020–2026: bentuk, angka hingga, dan sambungan ke ensemble."""

import unittest

import numpy as np
import pandas as pd

from src.core.catalog_models import (
    CATALOG_MODELS,
    MODEL_CYCLE,
    MODEL_DLINEAR,
    MODEL_FITS,
    MODEL_NLINEAR,
    MODEL_SPARSE,
    catalog_forecasts,
    forecast_cyclenet,
    forecast_dlinear,
    forecast_fits,
    forecast_nlinear,
    forecast_sparse_tsf,
)
from src.core.ensemble import DemandMatrix, model_forecasts
from src.core.forecast_link import production_model_label, shared_forecast_sentence


def _matrix(values: np.ndarray, start: str = "2026-01-05") -> DemandMatrix:
    dates = pd.date_range(start, periods=values.shape[1], freq="D")
    keys = [f"SKU{i:03d}" for i in range(values.shape[0])]
    return DemandMatrix(keys, dates, values.astype(float))


class ForecastLinkTests(unittest.TestCase):
    def test_names_the_production_model(self) -> None:
        records = {
            "bulan": {
                "model_produksi": "nlinear",
                "models": {"nlinear": {"label": "NLinear"}},
                "luar_sampel": {"models": {"nlinear": {"label": "NLinear"}}},
            }
        }
        self.assertEqual(production_model_label(records, "bulan"), "NLinear")
        self.assertIn("NLinear", shared_forecast_sentence(records, "bulan"))
        self.assertEqual(production_model_label({}, "bulan"), "")


class CatalogModelTests(unittest.TestCase):
    def test_constant_series_stays_near_level(self) -> None:
        values = np.full((3, 70), 4.0)
        matrix = _matrix(values)
        for forecast in (forecast_nlinear, forecast_dlinear, forecast_sparse_tsf, forecast_cyclenet, forecast_fits):
            out = forecast(matrix, 7)
            self.assertEqual(out.shape, (3,))
            self.assertTrue(np.isfinite(out).all(), forecast.__name__)
            np.testing.assert_allclose(out, np.full(3, 28.0), atol=1.5)

    def test_nlinear_continues_a_ramp(self) -> None:
        ramp = np.arange(60, dtype=float)
        out = forecast_nlinear(_matrix(ramp.reshape(1, -1)), 1)
        self.assertAlmostEqual(float(out[0]), 60.0, places=5)

    def test_stockout_tail_is_not_read_as_zero_demand(self) -> None:
        values = np.full((1, 50), 10.0)
        values[0, -14:] = np.nan
        out = forecast_nlinear(_matrix(values), 7)
        self.assertGreater(float(out[0]), 50.0)

    def test_empty_matrix(self) -> None:
        matrix = DemandMatrix([], pd.DatetimeIndex([]), np.zeros((0, 0)))
        ready, failed = catalog_forecasts(matrix, (7, 1))
        self.assertEqual(failed, {})
        self.assertEqual(set(ready), {1, 7})
        for horizon in ready:
            self.assertEqual(set(ready[horizon]), set(CATALOG_MODELS))
            for values in ready[horizon].values():
                self.assertEqual(values.shape, (0,))

    def test_weekly_pattern_is_finite_and_positive(self) -> None:
        days = 84
        dates = pd.date_range("2026-01-05", periods=days, freq="D")
        weekday = np.where(dates.dayofweek < 5, 6.0, 1.0)
        values = np.tile(weekday, (4, 1))
        matrix = _matrix(values)
        sparse = forecast_sparse_tsf(matrix, 7)
        cycle = forecast_cyclenet(matrix, 7)
        self.assertTrue(np.isfinite(sparse).all())
        self.assertTrue(np.isfinite(cycle).all())
        # 5 hari kerja × 6 + 2 hari libur × 1 = 32
        np.testing.assert_allclose(sparse, np.full(4, 32.0), atol=0.5)
        np.testing.assert_allclose(cycle, np.full(4, 32.0), atol=0.5)

    def test_models_join_the_shared_forecast(self) -> None:
        values = np.full((4, 40), 2.0)
        values[0, -5:] = np.nan
        forecasts, availability = model_forecasts(_matrix(values), 7)
        for name in CATALOG_MODELS:
            self.assertIn(name, forecasts)
            self.assertIn(name, availability.active)
            self.assertEqual(forecasts[name].shape, (4,))
            self.assertTrue(np.isfinite(forecasts[name]).all())
            self.assertTrue((forecasts[name] >= 0).all())
        self.assertGreater(float(forecasts[MODEL_NLINEAR][0]), 0.0)
        self.assertIn(MODEL_DLINEAR, forecasts)
        self.assertIn(MODEL_FITS, forecasts)
        self.assertIn(MODEL_SPARSE, forecasts)
        self.assertIn(MODEL_CYCLE, forecasts)


if __name__ == "__main__":
    unittest.main()
