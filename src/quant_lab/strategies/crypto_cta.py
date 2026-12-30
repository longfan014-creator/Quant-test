"""
NautilusTrader Crypto Trend CTA Strategy (Backtest + Live Sandbox Paper Trading).

Edge / Hypothesis:
- Crypto major spot pairs exhibit persistent medium-term trend regimes driven by
  momentum chasing and gradual capital inflows, interspersed with violent drawdowns.
- Entry: Donchian Channel breakout above prior N-bar high, gated by macro EMA filter.
- Sizing: ATR Volatility Targeting (equal risk budget per slot, capped at max_weight).
- Exit: Shorter Donchian Channel breakdown OR ATR Chandelier trailing stop.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.trading.strategy import Strategy


class CryptoTrendCTAConfig(StrategyConfig, frozen=True):
    bar_types: tuple[str, ...]
    venue_name: str = "BINANCE"
    entry_lookback: int = 42        # 42 x 4h = 7 days breakout
    exit_lookback: int = 20         # 20 x 4h = ~3.3 days channel exit
    trend_ema_period: int = 120     # 120 x 4h = 20 days macro regime filter
    atr_period: int = 20
    stop_atr_mult: float = 3.0      # Chandelier trailing stop distance in ATRs
    risk_per_trade: float = 0.015   # 1.5% equity risk per trade to stop distance
    max_weight_per_asset: float = 0.32  # Max 32% equity per coin (3 coins <= 96% cash)


class CryptoTrendCTAStrategy(Strategy):
    """Multi-asset Spot Crypto Trend CTA strategy with Volatility Targeting."""

    def __init__(self, config: CryptoTrendCTAConfig) -> None:
        super().__init__(config)
        self._venue = Venue(config.venue_name)
        self._bar_types: list[BarType] = [BarType.from_str(s) for s in config.bar_types]
        self._instrument_ids: list[InstrumentId] = [bt.instrument_id for bt in self._bar_types]

        max_hist = max(config.entry_lookback, config.exit_lookback, config.trend_ema_period, config.atr_period) + 5
        self._highs: dict[InstrumentId, deque[float]] = {iid: deque(maxlen=max_hist) for iid in self._instrument_ids}
        self._lows: dict[InstrumentId, deque[float]] = {iid: deque(maxlen=max_hist) for iid in self._instrument_ids}
        self._closes: dict[InstrumentId, deque[float]] = {iid: deque(maxlen=max_hist) for iid in self._instrument_ids}
        self._ema: dict[InstrumentId, float | None] = {iid: None for iid in self._instrument_ids}
        self._highest_since_entry: dict[InstrumentId, float] = {}
        self._last_close: dict[InstrumentId, float] = {}

        # Mark-to-market wallet equity history for unbiased daily Sharpe auditing
        self.equity_history: list[tuple[pd.Timestamp, float]] = []

    def on_start(self) -> None:
        for bt in self._bar_types:
            self.subscribe_bars(bt)
        self.log.info(
            f"Started CryptoTrendCTAStrategy on {len(self._bar_types)} instruments "
            f"(entry={self.config.entry_lookback}, exit={self.config.exit_lookback}, "
            f"ema={self.config.trend_ema_period}, stop_atr={self.config.stop_atr_mult})"
        )

    def on_bar(self, bar: Bar) -> None:
        iid = bar.bar_type.instrument_id
        h, l, c = float(bar.high), float(bar.low), float(bar.close)

        highs = self._highs[iid]
        lows = self._lows[iid]
        closes = self._closes[iid]

        # Capture PRIOR window statistics BEFORE appending current bar (strictly causal)
        ready = len(closes) >= max(self.config.entry_lookback, self.config.exit_lookback, self.config.atr_period + 1)
        prior_entry_high = max(list(highs)[-self.config.entry_lookback :]) if ready else float("inf")
        prior_exit_low = min(list(lows)[-self.config.exit_lookback :]) if ready else 0.0

        self._append_indicators(iid, h, l, c)

        # Record MTM equity snapshot
        ts = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC")
        total_eq = self._mark_to_market_equity()
        self._record_equity(ts, total_eq)

        if not ready or len(closes) < self.config.trend_ema_period:
            return

        atr = self._compute_atr(iid)
        if atr <= 0.0:
            return

        net_qty = self._net_quantity(iid)
        ema_val = self._ema[iid] or c

        if net_qty > 0.0:
            # Update trailing high watermark since entry
            prev_peak = self._highest_since_entry.get(iid, c)
            peak = max(prev_peak, h)
            self._highest_since_entry[iid] = peak
            trailing_stop = peak - self.config.stop_atr_mult * atr

            # Exit if channel breakdown OR Chandelier trailing stop breached
            if c < prior_exit_low or c < trailing_stop:
                self._exit_position(iid, c)
                self._highest_since_entry.pop(iid, None)
        else:
            # Entry: Donchian breakout + macro EMA uptrend filter
            if c > prior_entry_high and c > ema_val:
                self._enter_volatility_targeted_long(iid, c, atr, total_eq)

    def _append_indicators(self, iid: InstrumentId, high: float, low: float, close: float) -> None:
        self._highs[iid].append(high)
        self._lows[iid].append(low)
        self._closes[iid].append(close)
        self._last_close[iid] = close
        alpha = 2.0 / (self.config.trend_ema_period + 1.0)
        previous = self._ema[iid]
        self._ema[iid] = close if previous is None else alpha * close + (1.0 - alpha) * previous

    def _record_equity(self, ts: pd.Timestamp, equity: float) -> None:
        if equity > 0:
            self.equity_history.append((ts, equity))

    def _net_quantity(self, iid: InstrumentId) -> float:
        return float(self.portfolio.net_position(iid))

    def _exit_position(self, iid: InstrumentId, price: float) -> None:
        self.close_all_positions(iid)

    def _compute_atr(self, iid: InstrumentId) -> float:
        highs = list(self._highs[iid])
        lows = list(self._lows[iid])
        closes = list(self._closes[iid])
        n = self.config.atr_period
        if len(closes) < n + 1:
            return 0.0
        trs = []
        for i in range(-n, 0):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            trs.append(tr)
        return float(np.mean(trs))

    def _mark_to_market_equity(self) -> float:
        account = self.portfolio.account(self._venue)
        if account is None:
            return 0.0
        usdt_bal = account.balance_total(USDT)
        cash_eq = float(usdt_bal.as_double()) if usdt_bal is not None else 0.0
        pos_val = 0.0
        for iid in self._instrument_ids:
            qty = float(self.portfolio.net_position(iid))
            if qty != 0.0 and iid in self._last_close:
                pos_val += qty * self._last_close[iid]
        return cash_eq + pos_val

    def _enter_volatility_targeted_long(
        self,
        iid: InstrumentId,
        price: float,
        atr: float,
        total_equity: float,
    ) -> None:
        instrument = self.cache.instrument(iid)
        account = self.portfolio.account(self._venue)
        if instrument is None or account is None or total_equity <= 0.0:
            return

        free_usdt_bal = account.balance_free(USDT)
        free_cash = float(free_usdt_bal.as_double()) if free_usdt_bal is not None else 0.0
        if free_cash < 20.0:
            return

        stop_dist_pct = (self.config.stop_atr_mult * atr) / price
        if stop_dist_pct <= 1e-6:
            return

        # Volatility-targeted notional: risk_per_trade / stop_dist_pct, capped by slot budget & free cash
        target_notional = total_equity * (self.config.risk_per_trade / stop_dist_pct)
        max_slot_notional = total_equity * self.config.max_weight_per_asset
        notional = min(target_notional, max_slot_notional, free_cash * 0.98)

        if notional < 15.0:
            return

        raw_qty = notional / price
        qty = instrument.make_qty(raw_qty)
        if float(qty) <= 0.0:
            return

        order = self.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.BUY,
            quantity=qty,
            time_in_force=TimeInForce.GTC,
        )
        self.submit_order(order)
        self._highest_since_entry[iid] = price

    def on_stop(self) -> None:
        for bt in self._bar_types:
            self.unsubscribe_bars(bt)

    def get_equity_series(self) -> pd.Series:
        if not self.equity_history:
            return pd.Series(dtype=float)
        idx, vals = zip(*self.equity_history)
        s = pd.Series(vals, index=pd.DatetimeIndex(idx), name="equity")
        return s[~s.index.duplicated(keep="last")].sort_index()
