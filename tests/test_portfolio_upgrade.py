import unittest

import numpy as np
import pandas as pd

from quant_lab.risk.portfolio_risk import (
    DrawdownThrottle, RiskLimits, correlation_limit, simulate_risk, volatility_limit,
)
from quant_lab.runners.global_portfolio_lab import NO_LIMITS, PAIRS, capital_blend, paired_sharpe_intervals
from quant_lab.runners.portfolio_lab import ALLOC_COST, allocate
from quant_lab.strategies.etf_rotation import EtfRotationConfig, rotation_view


def sample(values):
    index = pd.date_range("2024-01-01", periods=len(values), tz="UTC")
    return pd.DataFrame(values, index=index, columns=["crypto", "etf"])


class PortfolioRiskTests(unittest.TestCase):
    def test_legacy_parity_and_no_future_inputs(self):
        rng = np.random.default_rng(13)
        daily = sample((1 + rng.normal(0, .01, size=(200, 2))).cumprod(axis=0))
        original, _ = allocate(daily, "risk_parity")
        replay, _ = simulate_risk(daily, limits=NO_LIMITS)
        np.testing.assert_allclose(original.daily, replay.daily, rtol=1e-12)
        self.assertTrue(original.fills.equals(replay.fills))
        _, first = simulate_risk(daily, on_alert=lambda _: None)
        altered = daily.copy()
        altered.iloc[-15:, 1] *= .7
        _, second = simulate_risk(altered, on_alert=lambda _: None)
        pd.testing.assert_frame_equal(first.iloc[:-15], second.iloc[:-15])
        for col in ["scale", "crypto", "etf", "vol_20d", "correlation_30d"]:
            self.assertAlmostEqual(first[col].iloc[-15], second[col].iloc[-15])
        self.assertTrue((first.last_input_date < first.index).all())
        np.testing.assert_allclose(first.cash + first.exposure, 1.)
        self.assertTrue((first.cash >= 0).all())

    def test_throttle_and_repeated_breaches(self):
        throttle = DrawdownThrottle()
        for nav, fraction, alarm in [(1., 1., False), (.92, .5, False), (.91, .5, False),
                                      (.88, .25, True), (.86, .25, False), (.928, .25, False),
                                      (.93, .5, False), (.96, .5, False), (.965, 1., False),
                                      (.87, .25, True), (1.01, .5, False), (1.01, 1., False)]:
            self.assertEqual(throttle.update(nav), (fraction, alarm))

    def test_overnight_joint_gap_cannot_be_hard_capped(self):
        daily = sample(np.ones((132, 2)))
        daily.iloc[122:] = .85
        alerts = []
        _, trace = simulate_risk(daily, on_alert=alerts.append)
        shock = trace.loc[daily.index[122]]
        self.assertEqual(shock.scale, 1.)
        self.assertLess(shock.drawdown, -.15)
        self.assertEqual(shock.next_dd_limit, .25)
        self.assertEqual(len(alerts), 1)
        self.assertLessEqual(trace.loc[daily.index[123], "exposure"], .25 + 1e-12)

    def test_etf_frozen_until_reopen(self):
        daily = sample(np.ones((135, 2)))
        daily.iloc[121:] = .85
        sessions = daily.index.delete([122, 123])
        _, trace = simulate_risk(daily, limits=RiskLimits(False, True, False),
                                 etf_sessions=sessions, on_alert=lambda _: None)
        locked = trace.loc[daily.index[122]]
        self.assertEqual(locked.scale, .25)
        self.assertGreater(locked.etf, .49)
        self.assertEqual(locked.crypto, 0.)
        self.assertAlmostEqual(trace.loc[daily.index[124], "exposure"], .25)
        np.testing.assert_allclose(trace.cost, trace.turnover * ALLOC_COST * trace.nav.shift().fillna(1.))

    def test_holiday_fee_cannot_push_exposure_above_feasible_cap(self):
        daily = sample(np.ones((135, 2)))
        daily.iloc[121:, 1] = .82
        _, trace = simulate_risk(daily, limits=RiskLimits(False, True, False),
                                 etf_sessions=daily.index.delete(122))
        locked = trace.loc[daily.index[122]]
        self.assertGreater(locked.crypto, 0.)
        self.assertAlmostEqual(locked.exposure, .5)

    def test_limits_and_correlation(self):
        self.assertEqual(volatility_limit([.2] * 19)[1], 1.)
        self.assertEqual(volatility_limit([0.] * 20)[1], 1.)
        vol, cap = volatility_limit([-.02, .02] * 10)
        self.assertAlmostEqual(cap, .12 / vol)
        self.assertEqual(correlation_limit(.50), 1.)
        self.assertEqual(correlation_limit(.501), .5)
        daily = sample(np.column_stack([np.exp(.01 * np.sin(np.arange(150)))] * 2))
        _, trace = simulate_risk(daily, limits=RiskLimits(False, False, True))
        np.testing.assert_allclose(trace.exposure, .5)
        with self.assertRaises(ValueError):
            simulate_risk(daily.drop(daily.index[52]))


class PortfolioLegTests(unittest.TestCase):
    def test_identical_paths_have_zero_paired_sharpe_delta(self):
        index = pd.date_range("2025-06-28", periods=130, tz="UTC")
        path = 1 + np.sin(np.arange(len(index))) * .02
        daily = pd.DataFrame({name + suffix: path for name in PAIRS for suffix in ("", "_calendar", "_guarded")},
                             index=index)
        result = paired_sharpe_intervals(daily, draws=50)
        np.testing.assert_allclose(result[["sharpe_delta", "p025", "p975"]], 0.)

    def test_blend_rebalances_before_new_month_return(self):
        daily = sample([[1., 1.], [2., 1.], [3., 1.], [6., 1.]])
        daily.index = pd.date_range("2025-01-29", periods=4, tz="UTC")
        nav, weights = capital_blend(daily.rename(columns={"crypto": "binary_3", "etf": "carver_3"}))
        self.assertEqual(nav.iloc[2], 2.)
        self.assertEqual(weights.transfer_turnover.iloc[-1], .5)
        self.assertAlmostEqual(nav.iloc[-1], 3 * (1 - .5 * ALLOC_COST))

    def test_one_leader_per_bucket_bonds_and_warmup(self):
        cfg = EtfRotationConfig(bar_types=(), safe_instrument_id="bond")
        closes = {"a": np.linspace(1, 2, 61), "b": np.linspace(1, 1.8, 61),
                  "c": np.linspace(1, 1.2, 61), "new": np.linspace(1, 3, 60), "bond": np.ones(61)}
        buckets = dict(a="domestic", b="domestic", c="overseas", new="other")
        _, flat = rotation_view(closes, "bond", cfg)
        self.assertGreater(flat["b"], 0)
        _, grouped = rotation_view(closes, "bond", cfg, buckets=buckets)
        self.assertEqual(grouped["b"], 0)
        self.assertEqual(grouped["new"], 0)
        self.assertGreater(grouped["c"], 0)
        closes["c"] = np.linspace(1, .8, 61)
        _, safe = rotation_view(closes, "bond", cfg, buckets=buckets)
        self.assertEqual(safe["bond"], .5)
        self.assertAlmostEqual(sum(safe.values()), 1.)
