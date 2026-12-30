"""
NautilusTrader Multi-Asset A-Share & Cross-Border ETF Rotation Strategy.

Edge / Hypothesis:
- Cross-asset momentum across low-correlation asset classes (A-share large/mid/growth,
  US Nasdaq-100, Gold, China Treasury Bonds) captures persistent macro trends.
- Dual Momentum Gate: Risk assets must show BOTH positive risk-adjusted momentum
  AND price above their trend moving average; otherwise capital rotates defensively
  into China Treasury Bond ETF (511010).
- Inverse-Volatility Weighting allocates equal risk across selected holdings.
- Strict Cash-Account Discipline: sells are submitted before buys; quantities are
  floored to A-share 100-share lots (1 手 = 100 份).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.trading.strategy import Strategy


class EtfRotationConfig(StrategyConfig, frozen=True):
    bar_types: tuple[str, ...]
    safe_instrument_id: str          # Defensive bond ETF e.g. "511010.CN_ETF"
    venue_name: str = "CN_ETF"
    mom_short: int = 20              # 20 trading days (~1 month)
    mom_long: int = 60               # 60 trading days (~3 months)
    vol_lookback: int = 20           # Realized volatility window
    trend_ma: int = 60               # Absolute momentum trend filter
    rebalance_days: int = 10         # Bi-weekly rebalance (low turnover)
    top_k: int = 2                   # Hold top-2 risk assets (or fallback to bonds)
    cash_buffer: float = 0.015       # 1.5% cash buffer for fees/lot rounding
    min_rebalance_drift: float = 0.03  # Skip tiny trades (<3% weight change)
    asset_buckets: tuple[str, ...] = ()
    session_counts: tuple[tuple[int, int], ...] = ()  # Only sessions with missing instruments.


def rotation_view(closes, safe, config, *, buckets=None):
    """Shared close-time diagnostics and inverse-volatility target weights."""
    diagnostics, eligible = {}, []
    for iid, data in closes.items():
        arr = np.asarray(data, dtype=float)
        if len(arr) < max(config.mom_short, config.mom_long, config.trend_ma, config.vol_lookback) + 1:
            continue
        short = arr[-1] / arr[-1 - config.mom_short] - 1.0
        long = arr[-1] / arr[-1 - config.mom_long] - 1.0
        rates = np.diff(arr[-1 - config.vol_lookback:]) / arr[-1 - config.vol_lookback:-1]
        vol = max(float(np.std(rates, ddof=1)) * np.sqrt(252.0), 0.05)
        sma = float(np.mean(arr[-config.trend_ma:]))
        score = (0.5 * short + 0.5 * long) / vol
        above = bool(arr[-1] > sma)
        diagnostics[iid] = (score, sma, above, vol)
    candidates = [iid for iid in diagnostics if iid != safe]
    if buckets:
        leaders = {}
        for iid in candidates:
            bucket = buckets[iid]
            if bucket not in leaders or diagnostics[iid][0] > diagnostics[leaders[bucket]][0]:
                leaders[bucket] = iid
        candidates = list(leaders.values())
    for iid in candidates:
        score, _, above, vol = diagnostics[iid]
        if score > 0 and above:
            eligible.append((iid, score, vol))
    selected = sorted(eligible, key=lambda row: row[1], reverse=True)[:config.top_k]
    weights = dict.fromkeys(closes, 0.0)
    budget = len(selected) / float(config.top_k)
    total = sum(1 / vol for _, _, vol in selected)
    for iid, _, vol in selected:
        weights[iid] = budget * ((1 / vol) / total)
    weights[safe] = 1.0 - budget
    return diagnostics, weights


class MultiAssetEtfRotationStrategy(Strategy):
    """Cross-asset Dual-Momentum + Inverse-Volatility ETF Rotation on NautilusTrader."""

    def __init__(self, config: EtfRotationConfig) -> None:
        super().__init__(config)
        self._venue = Venue(config.venue_name)
        self._bar_types: list[BarType] = [BarType.from_str(s) for s in config.bar_types]
        self._instrument_ids: list[InstrumentId] = [bt.instrument_id for bt in self._bar_types]
        self._safe_id = InstrumentId.from_str(config.safe_instrument_id)
        self._session_counts = dict(config.session_counts)
        self._buckets = (dict(zip(self._instrument_ids, config.asset_buckets, strict=True))
                         if config.asset_buckets else None)

        max_hist = max(config.mom_long, config.trend_ma, config.vol_lookback) + 5
        self._closes: dict[InstrumentId, deque[float]] = {iid: deque(maxlen=max_hist) for iid in self._instrument_ids}
        self._last_close: dict[InstrumentId, float] = {}

        # Multi-instrument daily synchronization barrier
        self._current_ts: int | None = None
        self._seen_today: set[InstrumentId] = set()
        self._trading_day_count: int = 0
        self._pending_buy_weights: dict[InstrumentId, float] | None = None

        self.equity_history: list[tuple[pd.Timestamp, float]] = []
        self.rebalance_log: list[dict[str, object]] = []

    def on_start(self) -> None:
        for bt in self._bar_types:
            self.subscribe_bars(bt)
        self.log.info(
            f"Started MultiAssetEtfRotationStrategy on {len(self._instrument_ids)} ETFs "
            f"(top_k={self.config.top_k}, rebalance={self.config.rebalance_days}d, safe={self._safe_id})"
        )

    def on_bar(self, bar: Bar) -> None:
        iid = bar.bar_type.instrument_id
        c = float(bar.close)
        self._closes[iid].append(c)
        self._last_close[iid] = c

        if self._current_ts != bar.ts_event:
            self._current_ts = bar.ts_event
            self._seen_today = {iid}
        else:
            self._seen_today.add(iid)

        # Wait until all ETF bars for this trading day have arrived
        if len(self._seen_today) < self._session_counts.get(bar.ts_event, len(self._instrument_ids)):
            return

        self._trading_day_count += 1
        ts = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC")
        total_eq = self._mark_to_market_equity()
        if total_eq > 0.0:
            self.equity_history.append((ts, total_eq))

        warmup = max(self.config.mom_long, self.config.trend_ma, self.config.vol_lookback) + 1
        if self._trading_day_count < warmup:
            return

        # Stage 2: Execute deferred buys after prior-day sells have settled into free CNY cash
        if self._pending_buy_weights is not None:
            weights = self._pending_buy_weights
            self._pending_buy_weights = None
            self._submit_buys(weights, total_eq)
            return

        if (self._trading_day_count - warmup) % self.config.rebalance_days == 0:
            self._rebalance(ts, total_eq)

    def _compute_target_weights(self) -> dict[InstrumentId, float]:
        active = {iid: data for iid, data in self._closes.items() if iid in self._seen_today}
        return rotation_view(active, self._safe_id, self.config, buckets=self._buckets)[1]

    def _rebalance(self, ts: pd.Timestamp, total_equity: float) -> None:
        if total_equity <= 0.0:
            return

        target_weights = self._compute_target_weights()
        investable = total_equity * (1.0 - max(self.config.cash_buffer, 0.03))

        sells: list[tuple[InstrumentId, int]] = []
        for iid in self._instrument_ids:
            if iid not in self._seen_today:
                continue
            price = self._last_close.get(iid, 0.0)
            if price <= 0.0:
                continue

            cur_qty = int(round(float(self.portfolio.net_position(iid))))
            cur_weight = (cur_qty * price) / total_equity
            tgt_weight = target_weights.get(iid, 0.0)

            if abs(tgt_weight - cur_weight) < self.config.min_rebalance_drift and tgt_weight > 0.0:
                continue

            target_shares = int((investable * tgt_weight) // (price * 100.0)) * 100
            delta = target_shares - cur_qty
            if delta <= -100:
                sell_qty = min(cur_qty, abs(delta))
                if sell_qty >= 100:
                    sells.append((iid, sell_qty))

        self.rebalance_log.append(
            {
                "date": str(ts.date()),
                "weights": {str(k.symbol): round(v, 3) for k, v in target_weights.items() if v > 0},
            }
        )

        if sells:
            # Stage 1: Submit sells first; defer buys to next bar once CNY cash settles
            for iid, qty_int in sells:
                inst = self.cache.instrument(iid)
                if inst is None:
                    continue
                order = self.order_factory.market(
                    instrument_id=iid,
                    order_side=OrderSide.SELL,
                    quantity=inst.make_qty(qty_int),
                    time_in_force=TimeInForce.GTC,
                )
                self.submit_order(order)
            self._pending_buy_weights = target_weights
        else:
            self._submit_buys(target_weights, total_equity)

    def _submit_buys(self, target_weights: dict[InstrumentId, float], total_equity: float) -> None:
        account = self.portfolio.account(self._venue)
        if account is None or total_equity <= 0.0:
            return
        cny_free = account.balance_free(CNY)
        free_cash = float(cny_free.as_double()) if cny_free is not None else 0.0
        # Keep a 4% buffer for overnight open-price gaps + commissions
        remaining_cash = free_cash * 0.96
        investable = total_equity * 0.96

        for iid, tgt_weight in target_weights.items():
            if iid not in self._seen_today or tgt_weight <= 0.0 or remaining_cash < 500.0:
                continue
            price = self._last_close.get(iid, 0.0)
            if price <= 0.0:
                continue
            cur_qty = int(round(float(self.portfolio.net_position(iid))))
            target_shares = int((investable * tgt_weight) // (price * 100.0)) * 100
            delta = target_shares - cur_qty
            if delta < 100:
                continue

            max_affordable = int(remaining_cash // (price * 100.0)) * 100
            buy_qty = min(delta, max_affordable)
            if buy_qty < 100:
                continue

            inst = self.cache.instrument(iid)
            if inst is None:
                continue
            order = self.order_factory.market(
                instrument_id=iid,
                order_side=OrderSide.BUY,
                quantity=inst.make_qty(buy_qty),
                time_in_force=TimeInForce.GTC,
            )
            self.submit_order(order)
            remaining_cash -= buy_qty * price * 1.02

    def _mark_to_market_equity(self) -> float:
        account = self.portfolio.account(self._venue)
        if account is None:
            return 0.0
        cny_bal = account.balance_total(CNY)
        cash_eq = float(cny_bal.as_double()) if cny_bal is not None else 0.0
        pos_val = 0.0
        for iid in self._instrument_ids:
            qty = float(self.portfolio.net_position(iid))
            if qty != 0.0 and iid in self._last_close:
                pos_val += qty * self._last_close[iid]
        return cash_eq + pos_val

    def on_stop(self) -> None:
        for bt in self._bar_types:
            self.unsubscribe_bars(bt)

    def get_equity_series(self) -> pd.Series:
        if not self.equity_history:
            return pd.Series(dtype=float)
        idx, vals = zip(*self.equity_history)
        s = pd.Series(vals, index=pd.DatetimeIndex(idx), name="equity")
        return s[~s.index.duplicated(keep="last")].sort_index()
