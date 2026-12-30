"""Institutional performance audit, IS/OOS breakdown, and tearsheet plotting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class AuditMetrics:
    label: str
    start_date: str
    end_date: str
    days: int
    total_return_pct: float
    cagr_pct: float
    ann_vol_pct: float
    sharpe_daily: float
    sortino_daily: float
    calmar: float
    max_drawdown_pct: float
    max_dd_duration_days: int
    final_equity: float


def compute_equity_metrics(
    equity: pd.Series,
    label: str,
    periods_per_year: int = 252,
) -> AuditMetrics:
    """
    Compute true daily-wallet-balance performance statistics (never closed-trade Sharpe).
    """
    s = equity.dropna().sort_index()
    # Resample to daily end-of-day wallet balance for unbiased Sharpe/Sortino
    daily = s.resample("1D").last().dropna()
    if len(daily) < 5:
        raise ValueError(f"Not enough daily observations ({len(daily)}) to audit {label}")

    rets = daily.pct_change().dropna()
    start_val = float(daily.iloc[0])
    end_val = float(daily.iloc[-1])
    total_ret = end_val / start_val - 1.0

    cal_days = max((daily.index[-1] - daily.index[0]).days, 1)
    years = cal_days / 365.25
    cagr = (end_val / start_val) ** (1.0 / max(years, 1e-6)) - 1.0 if end_val > 0 else -1.0

    ann_vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year))
    mean_ann = float(rets.mean() * periods_per_year)
    sharpe = mean_ann / ann_vol if ann_vol > 1e-12 else 0.0

    downside = rets[rets < 0.0]
    down_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else 0.0
    sortino = mean_ann / down_vol if down_vol > 1e-12 else 0.0

    rolling_max = daily.cummax()
    dd = daily / rolling_max - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    # Max drawdown duration in calendar days
    is_in_dd = dd < 0
    max_dd_days = 0
    dd_start: pd.Timestamp | None = None
    for ts, in_dd in is_in_dd.items():
        if in_dd and dd_start is None:
            dd_start = ts
        elif not in_dd and dd_start is not None:
            max_dd_days = max(max_dd_days, int((ts - dd_start).days))
            dd_start = None
    if dd_start is not None:
        max_dd_days = max(max_dd_days, int((daily.index[-1] - dd_start).days))

    return AuditMetrics(
        label=label,
        start_date=str(daily.index[0].date()),
        end_date=str(daily.index[-1].date()),
        days=cal_days,
        total_return_pct=round(total_ret * 100.0, 2),
        cagr_pct=round(cagr * 100.0, 2),
        ann_vol_pct=round(ann_vol * 100.0, 2),
        sharpe_daily=round(sharpe, 3),
        sortino_daily=round(sortino, 3),
        calmar=round(calmar, 3),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        max_dd_duration_days=max_dd_days,
        final_equity=round(end_val, 2),
    )


def summarize_trades(positions_df: pd.DataFrame) -> dict[str, float | int]:
    """Summarize closed round-trip trade statistics from NautilusTrader positions report."""
    if positions_df is None or positions_df.empty:
        return {"trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_pnl": 0.0}

    pnl_col = None
    for candidate in ("realized_pnl", "pnl"):
        if candidate in positions_df.columns:
            pnl_col = candidate
            break
    if pnl_col is None:
        return {"trades": len(positions_df), "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_pnl": 0.0}

    def _parse_money(val: object) -> float:
        if isinstance(val, (int, float)):
            return float(val)
        return float(str(val).split()[0].replace(",", ""))

    pnls = positions_df[pnl_col].dropna().map(_parse_money)
    if pnls.empty:
        return {"trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "avg_pnl": 0.0}

    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_profit = float(wins.sum())
    gross_loss = abs(float(losses.sum()))
    pf = gross_profit / gross_loss if gross_loss > 1e-12 else float("inf")
    return {
        "trades": int(len(pnls)),
        "win_rate_pct": round(len(wins) / len(pnls) * 100.0, 2),
        "profit_factor": round(pf, 3) if np.isfinite(pf) else 999.0,
        "avg_pnl": round(float(pnls.mean()), 2),
    }


def save_tearsheet(
    title: str,
    strategy_equity: pd.Series,
    benchmark_equity: pd.Series,
    benchmark_name: str,
    oos_split: str,
    periods_per_year: int,
    out_png: Path,
    out_json: Path,
    extra_summary: dict[str, object] | None = None,
) -> dict[str, AuditMetrics]:
    """Compute Full/IS/OOS metrics, save JSON audit, and plot a 3-panel tearsheet PNG."""
    strat_daily = strategy_equity.dropna().sort_index().resample("1D").last().dropna()
    bench_daily = benchmark_equity.dropna().sort_index().resample("1D").last().dropna()

    common = strat_daily.index.intersection(bench_daily.index)
    strat_daily = strat_daily.loc[common]
    bench_daily = bench_daily.loc[common]

    # Normalize benchmark to same starting equity for visual comparison
    bench_norm = bench_daily / bench_daily.iloc[0] * strat_daily.iloc[0]

    split_ts = pd.Timestamp(oos_split, tz="UTC")
    is_strat = strat_daily[strat_daily.index < split_ts]
    oos_strat = strat_daily[strat_daily.index >= split_ts]
    oos_bench = bench_norm[bench_norm.index >= split_ts]

    metrics = {
        "full": compute_equity_metrics(strat_daily, "Strategy (Full)", periods_per_year),
        "in_sample": compute_equity_metrics(is_strat, "Strategy (IS)", periods_per_year),
        "out_of_sample": compute_equity_metrics(oos_strat, "Strategy (OOS)", periods_per_year),
        "benchmark_full": compute_equity_metrics(bench_norm, f"{benchmark_name} (Full)", periods_per_year),
        "benchmark_oos": compute_equity_metrics(oos_bench, f"{benchmark_name} (OOS)", periods_per_year),
    }

    payload: dict[str, object] = {
        "title": title,
        "oos_split": oos_split,
        "metrics": {k: asdict(v) for k, v in metrics.items()},
    }
    if extra_summary:
        payload["trade_summary"] = extra_summary

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3-panel tearsheet
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0, 1.0]})
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Panel 1: Normalized Equity
    ax0 = axes[0]
    ax0.plot(strat_daily.index, strat_daily / strat_daily.iloc[0], label="Strategy", linewidth=1.8, color="#1f77b4")
    ax0.plot(bench_norm.index, bench_norm / bench_norm.iloc[0], label=benchmark_name, linewidth=1.3, color="#7f7f7f", alpha=0.8)
    ax0.axvline(split_ts, color="#d62728", linestyle="--", linewidth=1.2, label=f"OOS Split ({oos_split})")
    ax0.axvspan(split_ts, strat_daily.index[-1], color="#ffcccc", alpha=0.18)
    ax0.set_ylabel("Growth of 1.0")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left")

    # Panel 2: Underwater Drawdown
    ax1 = axes[1]
    dd_s = (strat_daily / strat_daily.cummax() - 1.0) * 100.0
    dd_b = (bench_norm / bench_norm.cummax() - 1.0) * 100.0
    ax1.fill_between(dd_s.index, dd_s, 0, color="#1f77b4", alpha=0.35, label="Strategy DD%")
    ax1.plot(dd_b.index, dd_b, color="#7f7f7f", linewidth=1.0, alpha=0.7, label=f"{benchmark_name} DD%")
    ax1.axvline(split_ts, color="#d62728", linestyle="--", linewidth=1.0)
    ax1.set_ylabel("Drawdown (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left")

    # Panel 3: Rolling 60-day Sharpe
    ax2 = axes[2]
    rets = strat_daily.pct_change()
    roll_sharpe = (rets.rolling(60).mean() / rets.rolling(60).std()) * np.sqrt(periods_per_year)
    ax2.plot(roll_sharpe.index, roll_sharpe, color="#2ca02c", linewidth=1.2, label="Rolling 60D Sharpe")
    ax2.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax2.axvline(split_ts, color="#d62728", linestyle="--", linewidth=1.0)
    ax2.set_ylabel("60D Sharpe")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return metrics
