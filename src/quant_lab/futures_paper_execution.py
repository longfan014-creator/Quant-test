"""Resumable binary perpetual sleeve shared by historical and paper execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor, isfinite

import pandas as pd

from quant_lab.runners.futures_lab import (
    CLEARANCE_FEE, FUTURES_FEE, INTERVAL, LEVERAGE, MAINTENANCE_MARGIN, MAX_NOTIONAL, SLIPPAGE, Position,
)
from quant_lab.signals.futures_cta_core import binary_target_notional


@dataclass(frozen=True)
class FuturesEvent:
    ts: pd.Timestamp
    symbol: str
    kind: str
    qty: float
    price: float
    amount: float
    pnl: float | None = None


class BinarySleeve:
    def __init__(self, symbol, cash, precision, trend, cost_multiplier=1, position=None):
        self.symbol = symbol
        self.cash = cash
        self.precision = precision
        self.trend = trend
        self.fee = (FUTURES_FEE + SLIPPAGE) * cost_multiplier
        self.position = Position(**position) if position else None

    def snapshot(self):
        return {"cash": self.cash, "position": asdict(self.position) if self.position else None}

    def equity(self, mark):
        return self.cash + (self.position.balance(mark) if self.position else 0.0)

    def _close(self, ts, price, kind):
        position = self.position
        assert position is not None
        cost = abs(position.qty) * price * (CLEARANCE_FEE if kind == "liquidation" else self.fee)
        proceeds = 0.0 if kind == "liquidation" else max(position.balance(price) - cost, 0.0)
        self.cash += proceeds
        self.position = None
        return FuturesEvent(ts, self.symbol, kind, -position.qty, price, cost, proceeds - position.committed_cash)

    def breach(self, ts, mark):
        pos = self.position
        if pos is not None and pos.balance(mark) <= abs(pos.qty) * mark * (MAINTENANCE_MARGIN + CLEARANCE_FEE):
            return self._close(ts, mark, "liquidation")
        return None

    def open_bar(self, ts, trade, mark, rate, funding_mark, signal, missing_mark=False, adverse=None):
        events = []
        position = self.position
        if position is not None:
            if isfinite(rate):
                transfer = -position.qty * funding_mark * rate
                position.isolated_cash += transfer
                events.append(FuturesEvent(ts, self.symbol, "funding", position.qty, funding_mark, transfer))
            if missing_mark:
                event = self.breach(ts, adverse) or self._close(ts, adverse, "mark_gap_exit")
            else:
                event = self.breach(ts, mark)
                if event is None:
                    stop = self.trend.stop_atr_mult * signal.atr
                    if position.qty > 0:
                        position.peak = max(position.peak, signal.prev_high)
                        exit_now = signal.prev_close < max(signal.exit_low, position.peak - stop)
                    else:
                        position.peak = min(position.peak, signal.prev_low)
                        exit_now = signal.prev_close > min(signal.exit_high, position.peak + stop)
                    if exit_now:
                        event = self._close(ts, trade, "rule_exit")
            if event is not None:
                events.append(event)
        elif not missing_mark and self.cash > 0 and isfinite(signal.ema) and signal.atr > 0 and signal.entry_side:
            budget = binary_target_notional(self.cash, signal.prev_close, signal.atr, self.trend.stop_atr_mult)
            scale = 10 ** self.precision
            quantity = floor(min(budget, MAX_NOTIONAL) / trade * scale) / scale
            notional = quantity * trade
            if notional >= 15:
                margin, cost = notional / LEVERAGE, notional * self.fee
                if margin + cost <= self.cash:
                    self.cash -= margin + cost
                    signed = int(signal.entry_side) * quantity
                    self.position = Position(signed, trade, margin, margin + cost, peak=trade)
                    events.append(FuturesEvent(ts, self.symbol, "entry", signed, trade, cost))
        return events

    def close_bar(self, ts, high, low):
        pos = self.position
        return self.breach(ts + INTERVAL - pd.Timedelta(milliseconds=1), low if pos.qty > 0 else high) if pos else None


def replay_binary_sleeve(symbol, data, initial, precision, trend, cost_multiplier):
    sleeve = BinarySleeve(symbol, initial, precision, trend, cost_multiplier)
    fills, events, path, closed = [], [], [], []
    for row in data.itertuples():
        ts = row.Index
        mark = row.f_open if row.mark_missing else row.m_open
        adverse = None
        if row.mark_missing and sleeve.position is not None:
            adverse = row.f_low * .99 if sleeve.position.qty > 0 else row.f_high * 1.01
        batch = sleeve.open_bar(ts, row.f_open, mark, row.rate, mark, row, row.mark_missing, adverse)
        event = sleeve.close_bar(ts, row.m_high, row.m_low)
        if event is not None:
            batch.append(event)
        for event in batch:
            legacy_qty = -event.qty if event.pnl is not None else event.qty
            events.append((event.ts, event.symbol, event.kind, legacy_qty, event.amount))
            if event.kind != "funding":
                fills.append(event.ts)
            if event.pnl is not None:
                closed.append((event.ts, event.pnl))
        path.append((ts + INTERVAL, sleeve.equity(row.m_close)))
    return pd.Series(dict(path)), fills, events, closed
