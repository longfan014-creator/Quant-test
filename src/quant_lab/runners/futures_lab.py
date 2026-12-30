"""Binance USDT perpetual trend and spot/perpetual funding carry backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_lab.comparison import BacktestResult, comparison, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_TIMEFRAME, CRYPTO_UNIVERSE, REPORTS_DIR
from quant_lab.data.research_data import futures_history
from quant_lab.data.store import MarketStore
from quant_lab.runners.audit_baselines import load_baseline_result
from quant_lab.signals.futures_cta_core import BASE_TREND, TrendParameters, binary_entry_side

INTERVAL = pd.Timedelta(hours=4)
FUTURES_FEE, SPOT_FEE, SLIPPAGE = 0.0005, 0.001, 0.0002
MAINTENANCE_MARGIN, CLEARANCE_FEE = 0.01, 0.005
LEVERAGE = 2.0
MAX_NOTIONAL = 100_000.0  # Each isolated sleeve is capped to limit the fixed-MMR approximation.
FUNDING_ENTRY, FUNDING_EXIT = 0.00012, 0.00002
BREAKEVEN_ENTRY = 1.5 * 2 * (SPOT_FEE + FUTURES_FEE + 2 * SLIPPAGE) / 90


@dataclass
class Position:
    qty: float                     # Signed perpetual quantity
    future_entry: float
    isolated_cash: float           # Initial collateral plus realized funding
    committed_cash: float
    spot_qty: float = 0.0          # Same base units as the short future for carry
    peak: float = 0.0

    def balance(self, mark: float) -> float:
        return self.isolated_cash + self.qty * (mark - self.future_entry)


def load_inputs() -> dict[str, pd.DataFrame]:
    store = MarketStore()
    inputs = {}
    try:
        for asset in CRYPTO_UNIVERSE:
            symbol = asset.nautilus_symbol
            futures = futures_history(symbol, "klines")
            mark = futures_history(symbol, "markPriceKlines")
            spot = store.load_crypto(symbol, CRYPTO_TIMEFRAME)
            spot.index -= INTERVAL     # Legacy store labels these bars at close.
            fund = futures_history(symbol, "fundingRate")
            boundary = fund.index.round("4h")
            if max(abs(fund.index - boundary)) > pd.Timedelta(minutes=2):
                raise ValueError(f"{symbol}: funding timestamp outside settlement model")
            fund.index = boundary
            hours = fund.index.to_series().diff().dt.total_seconds().div(3600)
            if fund.index.has_duplicates or not hours.iloc[1:].eq(fund["interval_hours"].iloc[1:]).all():
                raise ValueError(f"{symbol}: missing settlement or inconsistent funding intervals")
            start, end = max(futures.index[0], spot.index[0]), min(futures.index[-1], spot.index[-1])
            idx = pd.date_range(start, end, freq=INTERVAL)
            data = futures.add_prefix("f_").join(mark.add_prefix("m_")).join(spot.add_prefix("s_")).reindex(idx)
            needed = ["f_open", "f_high", "f_low", "f_close", "s_open", "s_high", "s_low", "s_close"]
            if data[needed].isna().any().any():
                raise ValueError(f"{symbol}: incomplete execution prices in archive overlap")
            # Gaps may remain on exchange outages even after REST recovery. Carry no
            # margin through those intervals. A previous incomplete mark path is explicit.
            data["mark_missing"] = data[["m_open", "m_high", "m_low", "m_close"]].isna().any(axis=1)
            data["rate"] = fund["rate"].reindex(idx)
            data["known_rate"] = data["rate"].ffill().shift(1)
            data["known_average"] = fund["rate"].rolling(21, min_periods=21).mean().reindex(idx).ffill().shift(1)
            # The funding tape ends at the last observed settlement before archive month-end.
            if idx[-1] >= fund.index[-1] + pd.Timedelta(hours=fund["interval_hours"].iloc[-1]):
                raise ValueError(f"{symbol}: funding tape ends before final held interval")
            inputs[symbol] = data
    finally:
        store.close()
    return inputs


def trend_indicators(data: pd.DataFrame, trend: TrendParameters = BASE_TREND) -> pd.DataFrame:
    close = data["f_close"]
    high, low = data["f_high"], data["f_low"]
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "ema": close.ewm(span=trend.ema_period, adjust=False, min_periods=trend.ema_period).mean(),
        "atr": tr.rolling(trend.atr_period).mean(),
        "entry_high": high.shift().rolling(trend.entry_lookback).max(),
        "entry_low": low.shift().rolling(trend.entry_lookback).min(),
        "exit_high": high.shift().rolling(trend.exit_lookback).max(),
        "exit_low": low.shift().rolling(trend.exit_lookback).min(),
    }).shift(1).assign(prev_close=close.shift(1), prev_high=high.shift(1), prev_low=low.shift(1))


def trend_entry_signal(indicators: pd.DataFrame) -> pd.Series:
    side = binary_entry_side(
        indicators["prev_close"], indicators["ema"], indicators["entry_high"],
        indicators["entry_low"], indicators["atr"],
    )
    return pd.Series(side, index=indicators.index, name="entry_side")


def simulate_sleeve(
    symbol, data, initial, precision, carry, exploratory=False, *,
    trend=BASE_TREND, cost_multiplier=1.0, entry_signal=None,
):
    indicators = trend_indicators(data, trend)
    signal = trend_entry_signal(indicators) if entry_signal is None else entry_signal
    if not signal.index.equals(data.index):
        raise ValueError(f"{symbol}: entry signal must match the bar clock")
    data = data.join(indicators).assign(entry_side=signal)
    if not carry:
        from quant_lab.futures_paper_execution import replay_binary_sleeve

        return replay_binary_sleeve(symbol, data, initial, precision, trend, cost_multiplier)
    cash, pos = initial, None
    fills, events, path, closed_pnl = [], [], [], []
    leverage = 1.0 if exploratory else LEVERAGE
    entry_rate, exit_rate = (BREAKEVEN_ENTRY, 0) if exploratory else (FUNDING_ENTRY, FUNDING_EXIT)
    futures_side_cost = (FUTURES_FEE + SLIPPAGE) * cost_multiplier
    spot_fee = SPOT_FEE * cost_multiplier
    spot_slippage = SLIPPAGE * cost_multiplier

    def close_position(ts, future_price, spot_price, reason):
        nonlocal cash, pos
        assert pos is not None
        if reason == "liquidation":
            margin_return = 0.0
            futures_cost = abs(pos.qty) * future_price * CLEARANCE_FEE
        else:
            futures_cost = abs(pos.qty) * future_price * futures_side_cost
            margin_return = max(pos.balance(future_price) - futures_cost, 0.0)
        proceeds = margin_return
        fills.append(ts)
        if pos.spot_qty:
            proceeds += pos.spot_qty * spot_price * (1 - spot_fee - spot_slippage)
            fills.append(ts)
        cash += proceeds
        closed_pnl.append((ts, proceeds - pos.committed_cash))
        events.append((ts, symbol, reason, pos.qty, futures_cost))
        pos = None

    def breached(mark):
        return pos.balance(mark) <= abs(pos.qty) * mark * (MAINTENANCE_MARGIN + CLEARANCE_FEE)

    for row in data.itertuples():
        ts = row.Index
        mark_at_open = row.f_open if row.mark_missing else row.m_open
        if pos is not None:
            if np.isfinite(row.rate):
                transfer = -pos.qty * mark_at_open * row.rate
                pos.isolated_cash += transfer
                events.append((ts, symbol, "funding", pos.qty, transfer))
            if row.mark_missing:
                # Margin reference is unavailable for this 4h interval. Stress using
                # the adverse traded extreme and order no new positions in the gap.
                adverse = row.f_low * 0.99 if pos.qty > 0 else row.f_high * 1.01
                close_position(ts, adverse, row.s_low, "liquidation" if breached(adverse) else "mark_gap_exit")
            elif breached(mark_at_open):
                close_position(ts, mark_at_open, row.s_open, "liquidation")
            else:
                weak_margin = exploratory and pos.balance(mark_at_open) < 0.30 * abs(pos.qty) * mark_at_open
                if row.known_average < exit_rate or row.known_rate < 0 or weak_margin:
                    close_position(ts, row.f_open, row.s_open, "rule_exit")
        elif not row.mark_missing and cash > 0:
            side, budget = 0, 0.0
            if row.known_average > entry_rate and row.known_rate > 0:
                side, budget = -1, cash * 0.85 / (row.s_open / row.f_open + 1 / leverage)
            qty = np.floor(min(budget, MAX_NOTIONAL) / row.f_open * 10 ** precision) / 10 ** precision
            if side and qty * row.f_open >= 15:
                margin = qty * row.f_open / leverage
                cost = qty * row.f_open * futures_side_cost
                spot_qty = qty
                total = margin + cost + spot_qty * row.s_open * (1 + spot_fee + spot_slippage)
                if total <= cash:
                    cash -= total
                    pos = Position(side * qty, row.f_open, margin, total, spot_qty, row.f_open)
                    fills.extend([ts, ts])
                    events.append((ts, symbol, "entry", pos.qty, cost))
        if pos is not None:
            worst_mark = row.m_low if pos.qty > 0 else row.m_high
            if breached(worst_mark):
                close_position(ts + INTERVAL - pd.Timedelta(milliseconds=1), worst_mark, row.s_low, "liquidation")
        residual = pos.balance(row.m_close) + pos.spot_qty * row.s_close if pos else 0.0
        path.append((ts + INTERVAL, cash + residual))
    return pd.Series(dict(path)), fills, events, closed_pnl


def run_variant(inputs, carry: bool, exploratory=False, *, trend=BASE_TREND, cost_multiplier=1.0, entry_signals=None):
    if not np.isfinite(cost_multiplier) or cost_multiplier <= 0:
        raise ValueError("Cost multiplier must be finite and positive")
    paths, fills, events, closed_pnl = [], [], [], []
    for asset in CRYPTO_UNIVERSE:
        symbol = asset.nautilus_symbol
        equity, traded, journal, closed = simulate_sleeve(
            symbol, inputs[symbol], 100_000 / len(CRYPTO_UNIVERSE), asset.size_precision, carry, exploratory,
            trend=trend, cost_multiplier=cost_multiplier,
            entry_signal=entry_signals[symbol] if entry_signals is not None else None,
        )
        paths.append(equity)
        fills.extend(traded)
        events.extend(journal)
        closed_pnl.extend(closed)
    total = pd.concat(paths, axis=1).dropna().sum(axis=1)
    last_stamp = total.index[-1]
    if last_stamp.hour < 20:  # Match the legacy crypto strategy's last full UTC-date mark.
        total = total.loc[total.index < last_stamp.normalize()]
    closed = pd.DataFrame(closed_pnl, columns=["timestamp", "closed_pnl"]).sort_values("timestamp")
    pnl = pd.Series(closed["closed_pnl"].to_numpy(), index=pd.DatetimeIndex(closed["timestamp"], tz="UTC"))
    result = BacktestResult(total, pd.DatetimeIndex(sorted(fills), tz="UTC"), pnl)
    ledger = pd.DataFrame(events, columns=["timestamp", "symbol", "event", "signed_futures_qty", "amount_usdt"])
    return result, ledger.sort_values("timestamp")


def main() -> None:
    folder = REPORTS_DIR / "futures"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    results = {"legacy_spot_cta": load_baseline_result("crypto")}
    diagnostics = []
    variants = (
        ("long_short_futures_cta", False, False),
        ("funding_carry_original", True, False),
        ("funding_basis_carry", True, True),
    )
    for name, carry, exploratory in variants:
        result, ledger = run_variant(inputs, carry, exploratory)
        results[name] = result
        if name == "long_short_futures_cta":
            result.daily.rename("equity").to_csv(folder / f"{name}_daily.csv", index_label="date")
        ledger.to_csv(folder / f"{name}_events.csv", index=False)
        result.fills.to_series(index=range(len(result.fills)), name="timestamp").to_csv(folder / f"{name}_fills.csv", index=False)
        result.closed_pnl.rename("closed_pnl").to_csv(folder / f"{name}_closed_trades.csv", index_label="timestamp")
        diagnostics.append({
            "strategy": name, "positive_entries": len(ledger.query("event == 'entry' and signed_futures_qty > 0")),
            "negative_entries": len(ledger.query("event == 'entry' and signed_futures_qty < 0")),
            "liquidations": ledger["event"].eq("liquidation").sum(),
            "net_funding_usdt": ledger.loc[ledger["event"].eq("funding"), "amount_usdt"].sum(),
            "mark_gap_exits": ledger["event"].eq("mark_gap_exit").sum(),
            "absent_mark_bars": sum(frame["mark_missing"].sum() for frame in inputs.values()),
        })
    metrics = comparison(results, CRYPTO_OOS_SPLIT, 365)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    daily = pd.DataFrame({name: result.daily for name, result in results.items()}).dropna()
    daily.to_csv(folder / "daily_equity.csv", index_label="date")
    returns = daily.pct_change(fill_method=None).dropna()
    returns.corr().to_csv(folder / "correlation_full.csv")
    returns.loc[utc_day(CRYPTO_OOS_SPLIT):].corr().to_csv(folder / "correlation_oos.csv")
    pd.DataFrame(diagnostics).to_csv(folder / "margin_and_funding.csv", index=False)
    print(metrics.loc[metrics["segment"].eq("OOS"), ["strategy", "cagr_pct", "sharpe_daily", "fills"]].to_string(index=False))


if __name__ == "__main__":
    main()
