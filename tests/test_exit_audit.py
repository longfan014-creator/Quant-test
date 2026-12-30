"""Deterministic audit fixtures, no network and no production ledger."""
import unittest

import numpy as np
import pandas as pd

from quant_lab.exit_replay import BASELINE, SPLIT, VARIANTS, post_exit, replay_sleeve
from quant_lab.runners.exit_audit import assess, diagnostics, paired_effects, verify
from quant_lab.comparison import BacktestResult


def market(sign=1):
    clock = pd.date_range("2024-01-02", periods=17, freq="4h", tz="UTC")
    frame = pd.DataFrame(dict(f_open=100., m_open=100., m_low=99., m_high=101., m_close=100.,
                              rate=np.nan, mark_missing=False, atr=2., ema=100., prev_close=100.,
                              prev_high=101., prev_low=99., exit_low=90., exit_high=110.,
                              entry_side=0), index=clock)
    frame.loc[clock[0], "entry_side"] = sign
    extreme = "high" if sign > 0 else "low"
    frame.loc[clock[0], "m_"+extreme] = 100+sign*9
    frame.loc[clock[1], ["prev_"+extreme, "prev_close", "f_open", "m_open", "rate"]] = [
        100+sign*9, 100+sign*7, 100+sign*2, 100+sign*2, .001]
    frame.loc[clock[1], "m_"+extreme] = 100+sign*10
    frame.loc[clock[2], ["prev_"+extreme, "prev_close", "f_open"]] = [100+sign*10, 100+sign*2, 100-sign*2]
    frame.loc[clock[2], "m_"+extreme] = 100+sign*16
    frame.loc[clock[14], "m_"+extreme] = 100+sign*40
    return frame


def simulate(frame, level=None, cost=1):
    return replay_sleeve(frame, "BTCUSDT", 3, 10000., level, cost)


class ExitAuditTests(unittest.TestCase):
    def test_r_units_closed_bar_exclusion_and_48h_window(self):
        for sign in (1, -1):
            frame = market(sign)
            path, events, (trade,) = simulate(frame)
            self.assertEqual([e.kind for e in events], ["entry", "funding", "rule_exit"])
            self.assertEqual(trade["holding_bars"], 2)
            self.assertEqual(trade["bars_to_mfe"], 2)
            self.assertAlmostEqual(trade["mfe_R"], 10/6)
            self.assertAlmostEqual(trade["mae_R"], -1/6)
            self.assertAlmostEqual(trade["post_stop_48h_favorable_R"], 3)
            self.assertAlmostEqual(trade["risk_usdt"], abs(events[0].qty)*6)
            self.assertAlmostEqual(trade["realized_R"], (path.iloc[-1]-10000)/trade["risk_usdt"])
            self.assertAlmostEqual(trade["giveback_R"], 10/6-trade["realized_R"])

    def test_partial_next_open_once_after_funding_and_proportional_costs(self):
        for sign in (1, -1):
            frame = market(sign)
            for cost in (1, 2):
                path, events, (trade,) = simulate(frame, 1.5, cost)
                self.assertEqual([e.kind for e in events], ["entry", "funding", "partial_tp", "rule_exit"])
                entry, funding, half, tail = events
                self.assertEqual(half.ts, frame.index[1])
                self.assertEqual(half.price, 100+sign*2)
                self.assertAlmostEqual(half.qty+tail.qty, -entry.qty)
                self.assertLessEqual(abs(half.qty), abs(entry.qty)/2)
                self.assertAlmostEqual(funding.amount, -entry.qty*half.price*.001)
                friction = sum(abs(e.qty)*e.price*.0007*cost for e in (entry, half, tail))
                pnl = -half.qty*(half.price-100)-tail.qty*(tail.price-100)+funding.amount-friction
                self.assertAlmostEqual(trade["net_pnl_usdt"], pnl)
                self.assertAlmostEqual(path.iloc[-1]-10000, pnl)
                self.assertEqual(trade["exit_ts"], frame.index[2])
            self.assertEqual(simulate(frame, 2.)[2][0]["partial_qty"], 0)

    def test_liquidation_or_rule_exit_cancels_partial(self):
        frame = market()
        frame.loc[frame.index[1], "prev_close"] = 99
        self.assertEqual([e.kind for e in simulate(frame, 1.5)[1]], ["entry", "funding", "rule_exit"])
        frame.loc[frame.index[0], "m_low"] = 1
        _, events, (trade,) = simulate(frame, 1.5)
        self.assertEqual([e.kind for e in events], ["entry", "liquidation"])
        self.assertEqual(trade["mfe_R"], 0)
        self.assertIsNone(trade["post_stop_48h_favorable_R"])

    def test_no_post_exit_leakage_or_incomplete_windows(self):
        frame = market()
        frame.index = pd.date_range(SPLIT-pd.Timedelta(hours=48), periods=17, freq="4h")
        self.assertIsNotNone(post_exit(frame, 0, 1, 100, 6))
        self.assertIsNone(post_exit(frame, 1, 1, 100, 6))
        self.assertIsNone(post_exit(frame, 12, 1, 100, 6))
        frame.loc[frame.index[2], "mark_missing"] = True
        self.assertIsNone(post_exit(frame, 0, 1, 100, 6))
        with self.assertRaises(ValueError):
            diagnostics(pd.DataFrame({"segment": ["OOS"], "exit_ts": [SPLIT]}))

    def test_gate_for_both_segments_and_stressed_cost(self):
        df = pd.DataFrame([dict(strategy=name, segment=seg, cost_multiplier=mult,
                                sharpe_daily=1., calmar=1., liquidations=0)
                           for name in VARIANTS for seg in ["IS", "OOS"] for mult in (1, 2)])
        name = "partial_tp_1_5R"
        self.assertFalse(assess(df)[name]["passed"])
        df.loc[df.strategy != BASELINE, "calmar"] = 1.1
        self.assertTrue(assess(df)[name]["passed"])
        stressed = (df.strategy == name) & (df.segment == "OOS") & (df.cost_multiplier == 2)
        for key, value in [("liquidations", 1), ("sharpe_daily", .99), ("calmar", .99), ("calmar", np.nan)]:
            bad = df.copy()
            bad.loc[stressed, key] = value
            self.assertFalse(assess(bad)[name]["passed"])

    def test_paired_attribution_only_counts_is_scale_outs(self):
        ref = pd.DataFrame(simulate(market())[2])
        alt = pd.DataFrame(simulate(market(), 1.5)[2])
        effects = paired_effects(ref, alt)
        self.assertEqual(effects["improved"], 1)
        self.assertAlmostEqual(effects["difference_R"], alt.realized_R.iloc[0]-ref.realized_R.iloc[0])
        self.assertEqual(paired_effects(ref, ref)["reduced"], 0)
        for invalid in (alt.assign(exit_ts=SPLIT), alt.assign(symbol="SOLUSDT")):
            with self.assertRaises(ValueError):
                paired_effects(ref, invalid)

    def test_native_reconciliation_rejects_even_one_ulp(self):
        clock = market().index
        series = pd.Series(1., index=clock)
        native = BacktestResult(series, clock, series)
        verify(native, native, frozen=False)
        changed = series.copy()
        changed.iloc[0] = np.nextafter(1., 2.)
        with self.assertRaises(AssertionError):
            verify(BacktestResult(changed, clock, series), native, frozen=False)
