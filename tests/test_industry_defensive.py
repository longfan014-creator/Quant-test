from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from quant_lab.config import ETF_SAFE_ASSET
from quant_lab.data.hithink_features import asof_feature_panels
from quant_lab.runners.factor_lab import rotation
from quant_lab.signals.industry_etf import industry_features, macro_gate, relative_panel


class IndustryDefensiveTest(TestCase):
    def test_breadth_is_trailing_and_boundary_is_strict(self):
        days = pd.bdate_range("2023-01-01", periods=64, tz="UTC")
        rising = np.linspace(1, 2, len(days))
        falling = rising[::-1]
        industries = pd.DataFrame({"a": rising, "b": rising, "c": falling, "d": falling, "e": falling}, index=days)
        broad = pd.Series(falling, index=days)
        original = macro_gate(industries, broad)
        self.assertEqual(original["breadth"].iloc[-1], .4)
        self.assertTrue(original["risk_on"].iloc[-1])
        industries.loc[days[-1], "b"] = .5
        revised = macro_gate(industries, broad)
        self.assertEqual(revised["breadth"].iloc[-1], .2)
        self.assertFalse(revised["risk_on"].iloc[-1])
        pd.testing.assert_frame_equal(original.iloc[:-1], revised.iloc[:-1])

    def test_relative_open_to_open_label_has_exact_horizon(self):
        days = pd.bdate_range("2024-01-01", periods=20, tz="UTC")
        opening = pd.DataFrame({"a": np.arange(1, 21.), "b": 2.}, index=days)
        raw = {"x": pd.DataFrame({"a": 1., "b": 3.}, index=days)}
        panel = relative_panel(raw, opening)
        first = panel.xs(days[0], level="date")
        self.assertTrue(first["label_entry"].eq(days[1]).all())
        self.assertTrue(first["label_exit"].eq(days[11]).all())
        self.assertAlmostEqual(first.loc["a", "target"], 2.5)
        self.assertAlmostEqual(first["target"].mean(), 0)
        opening.loc[days[11], "a"] = 200.
        changed = relative_panel(raw, opening)
        pd.testing.assert_series_equal(panel["x"], changed["x"])

    def test_risk_off_executes_next_open_and_resumes_only_on_rebalance(self):
        days = pd.bdate_range("2024-01-01", periods=14, tz="UTC")
        prices = pd.DataFrame({"risk": 1., ETF_SAFE_ASSET: 1.}, index=days)
        score = pd.DataFrame({"risk": 1.}, index=days)
        gate = score.gt(0)
        risk_on = pd.Series(True, index=days)
        risk_on.at[days[2]] = False
        _, turnover = rotation(score, gate, score, prices, prices, days[0], market_risk_on=risk_on)
        self.assertEqual(turnover["date"].tolist(), [days[1], days[3], days[11]])

    def test_hithink_observation_published_after_close_arrives_next_session(self):
        days = pd.bdate_range("2024-01-01", periods=2, tz="UTC")
        data = pd.DataFrame({
            "symbol": ["510300"], "factor": ["valuation_percentile"], "value": [.7],
            "observed_at": [days[0] + pd.Timedelta(hours=6)],
            "available_at": [days[0] + pd.Timedelta(hours=7, minutes=1)],
        })
        with TemporaryDirectory() as temp:
            path = Path(temp) / "features.parquet"
            data.to_parquet(path)
            output = asof_feature_panels(path, days, ("510300", "missing"))["ths_low_valuation_percentile"]
        self.assertTrue(pd.isna(output.at[days[0], "510300"]))
        self.assertAlmostEqual(output.at[days[1], "510300"], -.7)
        self.assertTrue(output["missing"].isna().all())

    def test_path_efficiency_preserves_direction_sign(self):
        days = pd.bdate_range("2024-01-01", periods=25, tz="UTC")
        up = np.linspace(10.0, 20.0, len(days))
        down = np.linspace(20.0, 10.0, len(days))
        close = pd.DataFrame({"up": up, "down": down}, index=days)
        amount = pd.DataFrame({"up": 1e7, "down": 1e7}, index=days)
        broad = pd.Series(up, index=days)
        eff = industry_features(close, amount, broad)["path_efficiency_20"]
        self.assertAlmostEqual(eff.loc[days[-1], "up"], 1.0)
        self.assertAlmostEqual(eff.loc[days[-1], "down"], -1.0)
