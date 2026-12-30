from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from quant_lab.data.hithink_aggregation import build_features
from quant_lab.data.hithink_features import HithinkAPIError, asof_feature_panels, read_api
from quant_lab.runners.factor_defensive import FIRST_SIGNAL, check_hithink_coverage
from quant_lab.runners.hithink_probe import probe_resources, summarize


class HithinkTest(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-01-01", periods=256, tz="UTC").as_unit("ns")
        self.baskets = pd.DataFrame({"session": self.days, "symbol": "512000", "member_count": 2,
                                     "available_at": self.days})
        self.members = self.baskets[["session", "symbol"]].merge(
            pd.DataFrame({"thscode": ["000001.SZ", "600000.SH"]}), how="cross")
        self.stocks = self.members.drop(columns="symbol").assign(
            limit_up=lambda d: d["thscode"].eq("000001.SZ"),
            limit_break=False, limit_down=False, org_net_cny=10., turnover_cny=100.,
            pb_mrq=lambda d: (d["session"].dt.day_of_year + 1).astype(float),
            pool_available_at=lambda d: d["session"] + pd.Timedelta(hours=8),
            lhb_available_at=lambda d: d["session"] + pd.Timedelta(hours=9),
            pb_available_at=lambda d: d["session"] + pd.Timedelta(hours=9))

    def test_complete_factors_use_after_close_and_do_not_fill_missing_sessions(self):
        stocks = self.stocks.copy()
        stocks.loc[stocks["session"].eq(self.days[21]), "lhb_available_at"] = pd.NaT
        result = build_features(self.members, self.baskets, self.days, stocks)
        limits = result.loc[result["factor"].eq("limit_net_strength")]
        self.assertEqual(limits["value"].iloc[0], .5)
        lhb = result.loc[result["factor"].eq("inst_lhb_net")].set_index("observed_at")
        self.assertEqual(lhb["value"].iloc[0], .1)
        self.assertNotIn(self.days[22] + pd.Timedelta(hours=7), lhb.index)
        self.assertIn(self.days[41] + pd.Timedelta(hours=7), lhb.index)
        self.assertEqual(result.loc[result["factor"].eq("valuation_percentile"), "value"].iloc[0], 1.)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "features.parquet"
            result.to_parquet(path)
            panels = asof_feature_panels(path, self.days, ["512000"])
        self.assertTrue(pd.isna(panels["ths_limit_net_strength"].iloc[0, 0]))
        self.assertEqual(panels["ths_limit_net_strength"].iloc[1, 0], .5)
        self.assertTrue(pd.isna(panels["ths_inst_lhb_net"].iloc[23, 0]))
        with self.assertRaisesRegex(ValueError, "basket counts"):
            build_features(self.members.iloc[1:], self.baskets, self.days, stocks)

    def test_roe_uses_announced_versions_and_preserves_prior_trading_days(self):
        days = self.days[:4]
        filings = pd.DataFrame(
            [(stock, period, value, pd.Timestamp(released, tz="UTC"))
             for stock in ("000001.SZ", "600000.SH")
             for period, value, released in (
                 ("2022-3", 3., "2022-10-20 09:00"),
                 ("2023-3", 8., "2024-01-01 08:00"),
                 ("2022-3", 4., "2024-01-02 08:00"))],
            columns=["thscode", "report", "roe_pct", "available_at"])
        output = build_features(self.members.iloc[:8], self.baskets.iloc[:4], days, filings=filings)
        self.assertEqual(output["value"].tolist(), [5., 4., 4.])
        self.assertEqual(output["observed_at"].min(), days[1] + pd.Timedelta(hours=7))

    def test_holiday_does_not_exhaust_one_trading_day_of_validity(self):
        days = pd.to_datetime(["2024-02-08", "2024-02-19", "2024-02-20"], utc=True)
        data = pd.DataFrame({
            "symbol": ["512000"], "factor": ["limit_net_strength"], "value": [.5],
            "observed_at": [days[0] + pd.Timedelta(hours=7)],
            "available_at": [days[0] + pd.Timedelta(hours=8)],
        })
        with TemporaryDirectory() as folder:
            path = Path(folder) / "factor.parquet"
            data.to_parquet(path)
            panel = asof_feature_panels(path, days, ["512000"])["ths_limit_net_strength"]
        self.assertEqual(panel.iloc[1, 0], .5)
        self.assertTrue(pd.isna(panel.iloc[2, 0]))

    def test_provider_disallows_private_routes_and_does_not_print_error_body(self):
        opaque = "transient" + "-test-token"
        response = Mock(status_code=403)
        response.json.return_value = {"message": opaque, "code": opaque}
        with patch("quant_lab.data.hithink_features.os.getenv", return_value=opaque), patch(
                "quant_lab.data.hithink_features.requests.get", return_value=response) as request:
            with self.assertRaises(HithinkAPIError):
                read_api("capital-flow")
            request.assert_not_called()
            with self.assertRaises(HithinkAPIError) as error:
                read_api("limit-up-pool")
            self.assertNotIn(opaque, str(error.exception))
            self.assertIsNone(error.exception.code)
            self.assertFalse(request.call_args.kwargs["allow_redirects"])

    def test_probe_rejects_wrong_date_and_does_not_treat_empty_board_as_coverage(self):
        session = "2024-01-02"
        data = {"timestamp": 0, "pagination": {"total": 1, "page": 1}, "item": [{"thscode": "000001.SZ"}]}
        self.assertEqual(summarize("limit-up-pool", session, data, "")[:2], ("response_period_mismatch", ""))
        data["item"] = []
        data["pagination"]["total"] = 0
        data["timestamp"] = pd.Timestamp("2024-01-02T08:00:00Z").value // 1_000_000
        self.assertEqual(summarize("limit-up-pool", session, data, "")[:2], ("empty_or_unverified_value", ""))
        response = {"data": {"thscode": "300033.SZ", "report": "2021-1", "abilities": [
            {"indicators": [{"index_id": "index_weighted_avg_roe", "value": "6.2"}]}]}}
        with patch("quant_lab.runners.hithink_probe.read_api", return_value=response) as read:
            results = probe_resources([], ["2021-1"], pause=0.)
        self.assertEqual(results[-1].verified_period, "2021-1")
        self.assertEqual(read.call_args.kwargs, {"thscode": "300033.SZ", "report": "2021-1"})

    def test_coverage_gate_rejects_recent_snapshot_that_changes_universe(self):
        dates = pd.bdate_range(FIRST_SIGNAL - pd.Timedelta(days=50), periods=1000, tz="UTC")
        index = pd.MultiIndex.from_product([dates, ["one", "two"]], names=["date", "symbol"])
        baseline = pd.DataFrame({"base": 1.}, index=index)
        full = pd.DataFrame(1., index=dates, columns=["one", "two"])
        recent = full.where(full.index.to_series().ge(dates[-1]), axis=0)
        with TemporaryDirectory() as folder:
            report = Path(folder) / "coverage.csv"
            with self.assertRaisesRegex(ValueError, "PIT coverage is insufficient"):
                check_hithink_coverage(baseline, {"recent": recent}, dates, report)
            self.assertTrue(pd.read_csv(report)["required_cells"].gt(0).all())
            accepted = check_hithink_coverage(baseline, {"recent": recent, "full": full}, dates, report)
            self.assertEqual(list(accepted), ["full"])


if __name__ == "__main__":
    unittest.main()
