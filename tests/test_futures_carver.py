from unittest import TestCase

import numpy as np
import pandas as pd

from quant_lab.carver_execution import FuturesTape, IsolatedBroker, simulate_carver
from quant_lab.config import CRYPTO_UNIVERSE
from quant_lab.signals.futures_cta_core import CarverParameters, combine_forecast, ewmac_inputs, fit_scales


class FuturesCarverTest(TestCase):
    def test_close_shift_scale_freeze_and_forecast_cap(self):
        clock = pd.date_range("2024-01-01", periods=500, freq="4h", tz="UTC")
        steps = np.arange(len(clock))
        price = pd.Series(100 * np.exp(0.001 * steps + 0.02 * np.sin(steps / 6)), index=clock)
        split = clock[400]
        raw, _ = ewmac_inputs(price, 16)
        altered = price.copy()
        altered.loc[split:] *= 10
        changed, _ = ewmac_inputs(altered, 16)
        scales = fit_scales({"BTC": raw}, split)
        pd.testing.assert_series_equal(scales, fit_scales({"BTC": changed}, split))
        pd.testing.assert_frame_equal(raw.loc[:split], changed.loc[:split])
        training = raw.loc[raw.index < split].dropna()
        np.testing.assert_allclose(training.mul(scales).abs().mean(), 10)
        self.assertLessEqual(combine_forecast(raw, scales).abs().max(), 20)

    def test_funding_partial_exit_and_fees_reconcile(self):
        broker = IsolatedBroker(CRYPTO_UNIVERSE[:1], 1)
        date = pd.Timestamp("2025-01-01", tz="UTC")
        broker.increase(0, 1, 10, 100, date)
        broker.settle(0, 100, .001, date)
        self.assertTrue(broker.reduce(0, 4, 100, date))
        self.assertTrue(broker.reduce(0, 6, 100, date))
        self.assertIsNone(broker.positions[0])
        self.assertAlmostEqual(broker.cash, 100_000 - 2.4)
        self.assertAlmostEqual(sum(amount for _, amount in broker.closed), -2.4)

    def test_short_liquidation_consumes_isolated_margin(self):
        broker = IsolatedBroker(CRYPTO_UNIVERSE[:1], 1)
        date = pd.Timestamp("2025-01-01", tz="UTC")
        broker.increase(0, -1, 10, 100, date)
        self.assertFalse(broker.check_margin(0, 120, date))
        self.assertTrue(broker.check_margin(0, 151, date))
        self.assertAlmostEqual(broker.cash, 100_000 - 500 - .7)
        self.assertAlmostEqual(broker.closed[-1][1], -500.7)

    def test_inertia_skips_subthreshold_target(self):
        dates = pd.date_range("2025-01-01", periods=6, freq="4h", tz="UTC")
        mark = np.full((6, 1), 100.0)
        vol = np.full((6, 1), .2)
        tape = FuturesTape(dates, CRYPTO_UNIVERSE[:1], mark, mark, mark, mark, mark, np.full_like(mark, np.nan))
        forecast = np.array([[.8], [1], [1], [1], [1], [1]])
        simulation = simulate_carver(tape, forecast, vol, CarverParameters())
        self.assertEqual(list(simulation.result.fills), [dates[1]])
