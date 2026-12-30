"""Run IS sensitivity, cost stress and randomized entry controls for perpetual CTA."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from quant_lab.comparison import comparison, performance, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, REPORTS_DIR
from quant_lab.runners.futures_lab import (
    BASE_TREND, FUTURES_FEE, INTERVAL, SLIPPAGE, load_inputs, run_variant,
    trend_entry_signal, trend_indicators,
)

ENTRY_WINDOWS = (28, 35, 42, 49, 56)
STOP_MULTIPLES = (2.0, 2.5, 3.0, 3.5, 4.0)
RANDOM_TRIALS = 100
SEED = 42
BASELINE = "frozen_cta_1x"


def sensitivity(inputs, split: pd.Timestamp, folder: Path) -> dict:
    training_inputs = {name: data.loc[data.index < split] for name, data in inputs.items()}
    rows = []
    for window, stop in product(ENTRY_WINDOWS, STOP_MULTIPLES):
        params = replace(BASE_TREND, entry_lookback=window, stop_atr_mult=stop)
        result, _ = run_variant(training_inputs, carry=False, trend=params)
        rows.append({
            "entry_lookback": window, "stop_atr_mult": stop,
            **performance(result.returns, 365), "fills": len(result.fills),
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(folder / "is_sensitivity.csv", index=False)
    surface = metrics.pivot(index="entry_lookback", columns="stop_atr_mult", values="sharpe_daily")
    default_row = ENTRY_WINDOWS.index(BASE_TREND.entry_lookback)
    default_col = STOP_MULTIPLES.index(BASE_TREND.stop_atr_mult)
    neighbors = surface.iloc[default_row - 1:default_row + 2, default_col - 1:default_col + 2]

    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    limit = max(1, float(np.nanmax(np.abs(surface.to_numpy()))))
    colors = ax.imshow(surface, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i, j in product(range(len(surface)), range(len(surface.columns))):
        value = surface.iloc[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 * limit else "black")
    ax.scatter(default_col, default_row, s=900, marker="s", facecolors="none", edgecolors="#e8a000", linewidths=2)
    ax.set(xticks=range(len(STOP_MULTIPLES)), xticklabels=STOP_MULTIPLES, xlabel="ATR stop multiple",
           yticks=range(len(ENTRY_WINDOWS)), yticklabels=ENTRY_WINDOWS, ylabel="Donchian entry lookback (4h bars)",
           title="Long/short perpetual CTA | IS daily Sharpe")
    fig.colorbar(colors, ax=ax, label="Annualized daily Sharpe")
    fig.savefig(folder / "is_sensitivity.png", dpi=150)
    plt.close(fig)
    return {
        "grid_cases": len(metrics),
        "grid_positive_sharpe": int(metrics["sharpe_daily"].gt(0).sum()),
        "grid_sharpe_min": float(metrics["sharpe_daily"].min()),
        "grid_sharpe_median": float(metrics["sharpe_daily"].median()),
        "grid_sharpe_max": float(metrics["sharpe_daily"].max()),
        "default_is_sharpe": float(surface.iloc[default_row, default_col]),
        "neighborhood_sharpe_min": float(neighbors.to_numpy().min()),
        "neighborhood_sharpe_max": float(neighbors.to_numpy().max()),
    }


def cost_stress(inputs, split: pd.Timestamp, folder: Path):
    results, details = {}, []
    for multiple in (1, 2, 3):
        name = BASELINE if multiple == 1 else f"cost_stress_{multiple}x"
        result, ledger = run_variant(inputs, carry=False, cost_multiplier=multiple)
        results[name] = result
        for segment, sample in (("IS", ledger.loc[ledger["timestamp"] < split]),
                                ("OOS", ledger.loc[ledger["timestamp"] >= split])):
            details.append({
                "strategy": name, "segment": segment, "cost_multiplier": multiple,
                "regular_cost_bps_per_side": (FUTURES_FEE + SLIPPAGE) * multiple * 10_000,
                **activity(sample),
            })
    output = comparison(results, CRYPTO_OOS_SPLIT, 365).merge(pd.DataFrame(details), on=["strategy", "segment"])
    output.to_csv(folder / "baseline_vs_new.csv", index=False)
    return results[BASELINE], output


def activity(ledger: pd.DataFrame) -> dict:
    entries = ledger.loc[ledger["event"].eq("entry"), "signed_futures_qty"]
    return {
        "long_entries": int(entries.gt(0).sum()),
        "short_entries": int(entries.lt(0).sum()),
        "trade_cost_usdt": ledger.loc[ledger["event"].isin(("entry", "rule_exit", "mark_gap_exit")), "amount_usdt"].sum(),
        "net_funding_usdt": ledger.loc[ledger["event"].eq("funding"), "amount_usdt"].sum(),
        "liquidations": int(ledger["event"].eq("liquidation").sum()),
    }


def random_controls(inputs, baseline, split: pd.Timestamp, folder: Path) -> dict:
    signals = pd.DataFrame({name: trend_entry_signal(trend_indicators(data)) for name, data in inputs.items()})
    expected = pd.date_range(signals.index[0], signals.index[-1], freq=INTERVAL)
    if not signals.index.equals(expected) or signals.isna().any().any():
        raise ValueError("Placebo signals must share a continuous 4-hour clock")
    oos = signals.index >= split
    bars_per_day = int(pd.Timedelta(days=1) / INTERVAL)
    if oos.sum() % bars_per_day or signals.index[oos][0] != split:
        raise ValueError("Placebo requires whole UTC days beginning at the OOS boundary")
    days = int(oos.sum()) // bars_per_day
    offsets = np.random.default_rng(SEED).choice(np.arange(1, days), size=RANDOM_TRIALS, replace=False)
    original_oos = signals.loc[oos].to_numpy()
    rows = []
    for trial, offset in enumerate(offsets, 1):
        shifted = signals.copy()
        shifted.loc[oos] = np.roll(original_oos, int(offset) * bars_per_day, axis=0)
        result, ledger = run_variant(inputs, carry=False, entry_signals={name: shifted[name] for name in signals})
        rows.append({
            "trial": trial, "offset_utc_days": int(offset),
            **performance(result.returns.loc[split:], 365),
            "fills": int((result.fills.normalize() >= split).sum()),
            **activity(ledger.loc[ledger["timestamp"] >= split]),
        })
    trials = pd.DataFrame(rows)
    distribution = trials["sharpe_daily"]
    observed = performance(baseline.returns.loc[split:], 365)["sharpe_daily"]
    if not np.isfinite(distribution).all() or not np.isfinite(observed):
        raise ValueError("Undefined Sharpe in the observed strategy or a placebo draw")
    exceedances = int(distribution.ge(observed).sum())
    trials.to_csv(folder / "random_signals_100.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.hist(distribution, bins=16, color="#6c93b0", edgecolor="white")
    ax.axvline(observed, linestyle="-", color="#b3472d", label=f"Frozen CTA: {observed:.2f}")
    ax.axvline(distribution.quantile(.95), linestyle="--", color="#223f57", label="Random controls: 95th percentile")
    ax.set(title="OOS randomized entry controls", xlabel="Annualized daily Sharpe", ylabel="Runs")
    ax.legend()
    fig.savefig(folder / "random_signals.png", dpi=150)
    plt.close(fig)
    return {
        "seed": SEED, "trials": len(trials), "distinct_offsets": trials["offset_utc_days"].nunique(),
        "observed_oos_sharpe": float(observed), "random_median_sharpe": float(distribution.median()),
        "random_sharpe_p05": float(distribution.quantile(.05)), "random_sharpe_p95": float(distribution.quantile(.95)),
        "random_sharpe_max": float(distribution.max()), "exceedances": exceedances,
        "empirical_one_sided_tail": (exceedances + 1) / (len(trials) + 1),
        "oos_fills_random_median": float(trials["fills"].median()),
        "oos_fills_observed": int((baseline.fills.normalize() >= split).sum()),
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    folder = REPORTS_DIR / "robustness" / "futures_cta"
    folder.mkdir(parents=True, exist_ok=True)
    split = utc_day(CRYPTO_OOS_SPLIT)
    inputs = load_inputs()
    grid = sensitivity(inputs, split, folder)
    baseline, costs = cost_stress(inputs, split, folder)
    random = random_controls(inputs, baseline, split, folder)
    (folder / "summary.json").write_text(json.dumps({"is_sensitivity": grid, "monte_carlo": random}, indent=2),
                                         encoding="utf-8")
    print(costs.loc[costs["segment"].eq("OOS"),
                    ["strategy", "cagr_pct", "sharpe_daily", "max_drawdown_pct", "fills"]].to_string(index=False))
    print(f"OOS placebo exceedances: {random['exceedances']}/{random['trials']}; "
          f"empirical tail = {random['empirical_one_sided_tail']:.4f}")


if __name__ == "__main__":
    main()
