"""Research-only observations and one optional scale-out on the frozen BinarySleeve."""
from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd

from quant_lab.comparison import BacktestResult, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_UNIVERSE
from quant_lab.futures_paper_execution import BinarySleeve, FuturesEvent
from quant_lab.runners.futures_lab import INTERVAL, trend_entry_signal, trend_indicators
from quant_lab.signals.futures_cta_core import BASE_TREND

SPLIT = utc_day(CRYPTO_OOS_SPLIT)
END = utc_day("2026-12-01")
BASELINE = "baseline_full_exit"
VARIANTS = {BASELINE: None, "partial_tp_1_5R": 1.5, "partial_tp_2_0R": 2.0}


def signals(data):
    levels = trend_indicators(data)
    return data.join(levels).assign(entry_side=trend_entry_signal(levels))


def reduce_half(sleeve, ts, price):
    """Release a pro-rata share of the actual funded balance and original capital."""
    position = sleeve.position
    scale = 10 ** sleeve.precision
    units = round(abs(position.qty) * scale)
    closed = units // 2
    if not closed:
        return None
    fraction = closed / units
    qty = math.copysign(closed / scale, position.qty)
    cost = abs(qty) * price * sleeve.fee
    proceeds = max(0., fraction * position.balance(price) - cost)
    pnl = proceeds - fraction * position.committed_cash
    sleeve.cash += proceeds
    position.qty = math.copysign((units - closed) / scale, position.qty)
    position.isolated_cash *= 1 - fraction
    position.committed_cash *= 1 - fraction
    return FuturesEvent(ts, sleeve.symbol, "partial_tp", -qty, price, cost, pnl)


def post_exit(frame, i, sign, price, distance):
    """A rule exit is an open fill. Its own bar is the first unheld bar."""
    stamp = frame.index[i]
    boundary = SPLIT if stamp < SPLIT else END
    if stamp + 12 * INTERVAL > boundary:
        return None
    tail = frame.iloc[i:i + 12]
    if len(tail) != 12 or tail.mark_missing.any() or tail.index[-1] != stamp + 11 * INTERVAL:
        return None
    best = tail.m_high.max() if sign > 0 else tail.m_low.min()
    return max(0., sign * (best - price) / distance)


@dataclass
class Episode:
    entry: FuturesEvent
    distance: float
    holding: int = 0
    mfe: float = 0.
    mae: float = 0.
    best_bar: int = 1
    partial: FuturesEvent | None = None
    due: bool = False
    funding: float = 0.

    @property
    def sign(self):
        return 1 if self.entry.qty > 0 else -1

    def observe(self, row, threshold, liquidated):
        self.holding += 1
        best, worst = (row.m_high, row.m_low) if self.sign > 0 else (row.m_low, row.m_high)
        favorable = self.sign * (best - self.entry.price) / self.distance
        adverse = self.sign * (worst - self.entry.price) / self.distance
        # Intrabar ordering is unknown. Do not credit a favorable move on a liquidation bar.
        if not liquidated and favorable > self.mfe:
            self.mfe, self.best_bar = favorable, self.holding
        self.mae = min(self.mae, adverse)
        self.due = threshold is not None and self.partial is None and self.mfe >= threshold

    def finish(self, event, frame, i):
        partial = self.partial
        pnl = event.pnl + (partial.pnl if partial else 0.)
        risk = abs(self.entry.qty) * self.distance
        realized = pnl / risk
        reversal = None
        if pnl < 0 and event.kind == "rule_exit":
            reversal = post_exit(frame, i, self.sign, event.price, self.distance)
        return dict(
            segment="IS" if event.ts < SPLIT else "OOS", symbol=event.symbol,
            side="long" if self.sign > 0 else "short", entry_ts=self.entry.ts, exit_ts=event.ts,
            holding_bars=self.holding, realized_R=realized, mfe_R=self.mfe, mae_R=self.mae,
            giveback_R=self.mfe - realized, bars_to_mfe=self.best_bar,
            post_stop_48h_favorable_R=reversal, entry_price=self.entry.price, exit_price=event.price,
            entry_qty=self.entry.qty, entry_atr=self.distance / BASE_TREND.stop_atr_mult,
            risk_usdt=risk, net_pnl_usdt=pnl, funding_usdt=self.funding, exit_reason=event.kind,
            friction_usdt=self.entry.amount + event.amount + (partial.amount if partial else 0.),
            partial_ts=partial.ts if partial else None, partial_qty=abs(partial.qty) if partial else 0.,
            partial_price=partial.price if partial else None)


def replay_sleeve(frame, symbol, precision, initial, threshold, multiplier):
    sleeve = BinarySleeve(symbol, initial, precision, BASE_TREND, multiplier)
    episode = None
    path, events, trades = {}, [], []
    for i, row in enumerate(frame.itertuples()):
        ts = row.Index
        mark = row.f_open if row.mark_missing else row.m_open
        adverse = None
        if row.mark_missing and sleeve.position:
            adverse = row.f_low * .99 if sleeve.position.qty > 0 else row.f_high * 1.01
        # The original engine settles funding, tests isolated maintenance and applies
        # the existing full exit before a previous bar's pending take-profit.
        batch = sleeve.open_bar(ts, row.f_open, mark, row.rate, mark, row, row.mark_missing, adverse)
        for event in batch:
            events.append(event)
            if event.kind == "entry":
                episode = Episode(event, BASE_TREND.stop_atr_mult * row.atr)
            elif event.kind == "funding":
                episode.funding += event.amount
            else:
                trades.append(episode.finish(event, frame, i))
                episode = None
        if episode and episode.due:
            partial = reduce_half(sleeve, ts, row.f_open)
            if partial:
                episode.partial = partial
                events.append(partial)
        breach = sleeve.close_bar(ts, row.m_high, row.m_low)
        if episode:
            episode.observe(row, threshold, breach is not None)
        if breach:
            events.append(breach)
            trades.append(episode.finish(breach, frame, i))
            episode = None
        path[ts + INTERVAL] = sleeve.equity(row.m_close)
    return pd.Series(path), events, trades


def replay(frames, threshold, multiplier):
    paths, ledger, trades = [], [], []
    for asset in CRYPTO_UNIVERSE:
        symbol = asset.nautilus_symbol
        path, events, closed = replay_sleeve(frames[symbol], symbol, asset.size_precision,
                                             100_000 / len(CRYPTO_UNIVERSE), threshold, multiplier)
        paths.append(path)
        ledger.extend(events)
        trades.extend(closed)
    nav = pd.concat(paths, axis=1).dropna().sum(axis=1)
    if nav.index[-1].hour < 20:
        nav = nav.loc[nav.index < nav.index[-1].normalize()]
    log = pd.DataFrame(ledger).sort_values("ts", kind="stable")
    fills = pd.DatetimeIndex(log.loc[log.kind.ne("funding"), "ts"])
    closed = pd.DataFrame(trades).sort_values("exit_ts", kind="stable").reset_index(drop=True)
    pnl = closed.set_index("exit_ts").net_pnl_usdt
    return BacktestResult(nav, fills, pnl), log, closed
