"""Shared net performance and execution-count conventions for research reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


def utc_day(value) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


@dataclass
class BacktestResult:
    equity: pd.Series
    fills: pd.DatetimeIndex
    closed_pnl: pd.Series | None = None

    @property
    def daily(self) -> pd.Series:
        equity = self.equity.sort_index()
        return equity.resample("1D").last().dropna()

    @property
    def returns(self) -> pd.Series:
        return self.daily.pct_change(fill_method=None).dropna()


def daily_sharpe(returns: pd.Series, periods: int) -> float:
    vol = returns.std(ddof=1)
    return float(returns.mean() / vol * np.sqrt(periods)) if vol > 1e-12 else float("nan")


def performance(returns: pd.Series, periods: int) -> dict[str, float | int]:
    if returns.empty:
        return {}
    if returns.lt(-1).any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid net returns")
    nav = (1 + returns).cumprod()
    peaks = nav.cummax().clip(lower=1)
    drawdown = nav / peaks - 1
    start = nav.index[0] - pd.Timedelta(days=1)
    last_peak = start
    underwater = 0
    was_underwater = False
    for date, depth in drawdown.items():
        is_underwater = depth < -1e-12
        if is_underwater or was_underwater:
            underwater = max(underwater, (date - last_peak).days)
        if not is_underwater:
            last_peak = date
        was_underwater = is_underwater
    years = max((nav.index[-1] - start).days, 1) / 365.25
    up, down = returns[returns > 0], returns[returns < 0]
    return {
        "net_return_pct": 100 * (nav.iloc[-1] - 1),
        "cagr_pct": 100 * (nav.iloc[-1] ** (1 / years) - 1),
        "sharpe_daily": daily_sharpe(returns, periods),
        "max_drawdown_pct": 100 * drawdown.min(),
        "underwater_days": underwater,
        "daily_win_rate_pct": 100 * len(up) / len(returns),
        "daily_payoff_ratio": up.mean() / -down.mean() if len(up) and len(down) else float("nan"),
        "days_observed": len(returns),
    }


def closed_trade_metrics(pnl: pd.Series | None, first, last) -> dict:
    if pnl is None:
        return {}
    pnl = pnl.loc[(pnl.index.normalize() >= first) & (pnl.index.normalize() <= last)]
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    return {
        "closed_trades": len(pnl),
        "trade_win_rate_pct": 100 * len(wins) / len(pnl) if len(pnl) else np.nan,
        "trade_payoff_ratio": wins.mean() / -losses.mean() if len(wins) and len(losses) else np.nan,
        "trade_profit_factor": wins.sum() / -losses.sum() if len(losses) else np.nan,
    }


def comparison(
    results: Mapping[str, BacktestResult], split: str, periods: int,
    start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    cutoff = utc_day(split)
    start = start if start is not None else max(r.returns.index.min() for r in results.values())
    end = end if end is not None else min(r.returns.index.max() for r in results.values())
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("The results have no common dated return observations")
    shared_days = None
    for result in results.values():
        index = result.returns.index
        shared_days = index if shared_days is None else shared_days.intersection(index)
    rows = []
    for name, result in results.items():
        daily = result.daily.reindex(shared_days)
        # The common cover includes returns from the previous available mark.
        returns = daily.pct_change(fill_method=None)
        if len(daily):
            returns.iloc[0] = result.returns.at[daily.index[0]]
        returns = returns.loc[start:end]
        days = result.fills.normalize()
        for segment, sample in (("IS", returns[returns.index < cutoff]), ("OOS", returns[returns.index >= cutoff])):
            if sample.empty:
                continue
            first, last = sample.index[[0, -1]]
            rows.append({
                "strategy": name, "segment": segment,
                "start": first.date(), "end": last.date(),
                **performance(sample, periods),
                **closed_trade_metrics(result.closed_pnl, first, last),
                "fills": int(((days >= first) & (days <= last)).sum()),
            })
    return pd.DataFrame(rows)
