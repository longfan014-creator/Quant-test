"""Frozen three-contract USD-M exit audit. Research outputs only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quant_lab.comparison import comparison
from quant_lab.config import CRYPTO_UNIVERSE, PROJECT_ROOT, REPORTS_DIR
from quant_lab.exit_replay import BASELINE, END, SPLIT, VARIANTS, replay, signals
from quant_lab.runners.futures_carver_lab import load_market
from quant_lab.runners.futures_lab import FUTURES_FEE, SLIPPAGE, run_variant

OUT = REPORTS_DIR / "exit_audit"
FROZEN = REPORTS_DIR / "futures" / "long_short_futures_cta_daily.csv"
IMPROVEMENT = .05


def diagnostics(sample):
    if not sample.segment.eq("IS").all() or (sample.exit_ts >= SPLIT).any():
        raise ValueError("Diagnostics must use IS exits only")
    winners = sample[sample.realized_R.gt(0)]
    ratios = (winners.giveback_R / winners.mfe_R.where(winners.mfe_R.gt(0))).dropna()
    reversals = sample.post_stop_48h_favorable_R.dropna()
    return dict(closed=len(sample), winners=len(winners), losing_stops_observed=len(reversals),
                winners_bars_to_mfe_median=float(winners.bars_to_mfe.median()),
                winners_giveback_fraction={str(q): float(ratios.quantile(q)) for q in (.25, .5, .75)},
                winners_giveback_R_median=float(winners.giveback_R.median()),
                post_stop_median_R=float(reversals.median()), post_stop_above_1R_share=float((reversals >= 1).mean()),
                trades_below_minus_1R=int((sample.mae_R < -1).sum()))


def paired_effects(baseline, candidate):
    """Compare like-for-like trades in units of each entry's original risk."""
    keys = ["symbol", "side", "entry_ts", "exit_ts"]
    for trades in (baseline, candidate):
        if not trades.segment.eq("IS").all() or (trades.exit_ts >= SPLIT).any():
            raise ValueError("Trade attribution requires IS only")
    ref = baseline.set_index(keys, verify_integrity=True).sort_index()
    alt = candidate.set_index(keys, verify_integrity=True).sort_index()
    if not ref.index.equals(alt.index):
        raise ValueError("Unmatched IS trades")
    delta = (alt.realized_R - ref.realized_R)[alt.partial_qty > 0]
    return dict(reduced=len(delta), improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                gained_R=float(delta[delta > 0].sum()), lost_R=float(delta[delta < 0].sum()),
                difference_R=float(delta.sum()))


def verify(result, native, frozen=True):
    if not result.equity.index.equals(native.equity.index) or not result.fills.equals(native.fills):
        raise ValueError("Original daily clock or fill timestamps changed")
    np.testing.assert_array_equal(result.equity.to_numpy(), native.equity.to_numpy())
    # Several symbols can exit at one open. The native ledger has no symbol in
    # its closed-PnL series, and does not guarantee ordering within that instant.
    if sorted(result.closed_pnl.items()) != sorted(native.closed_pnl.items()):
        raise ValueError("Closed timestamp/PnL pairs differ")
    if frozen:
        reference = pd.read_csv(FROZEN, dtype={"equity": str})
        dates = pd.DatetimeIndex(pd.to_datetime(reference.date, utc=True))
        if not result.daily.index.equals(dates):
            raise ValueError("Frozen daily dates changed")
        np.testing.assert_array_equal(result.daily.to_numpy(), reference.equity.map(float).to_numpy())


def measurements(results, logs, multiple):
    metrics = comparison(results, SPLIT, 365)
    metrics["cost_multiplier"] = multiple
    metrics["cost_bps_per_side"] = (FUTURES_FEE + SLIPPAGE) * 1e4 * multiple
    metrics["calmar"] = metrics.cagr_pct / metrics.max_drawdown_pct.abs().replace(0, np.nan)
    metrics["profit_factor"] = metrics.trade_profit_factor
    for row in metrics.itertuples():
        events = logs[row.strategy]
        subset = events[events.ts.dt.date.between(row.start, row.end)]
        executions = subset[subset.kind.ne("funding")]
        daily = results[row.strategy].daily
        notional = (executions.qty.abs() * executions.price).groupby(executions.ts.dt.normalize()).sum()
        turnover = notional.reindex(daily.index, fill_value=0.) / daily.shift()
        metrics.loc[row.Index, "annual_turnover_x"] = 365 * turnover.loc[str(row.start):str(row.end)].mean()
        metrics.loc[row.Index, "liquidations"] = int((subset.kind == "liquidation").sum())
        metrics.loc[row.Index, "partial_fills"] = int((subset.kind == "partial_tp").sum())
        metrics.loc[row.Index, "funding_usdt"] = subset.loc[subset.kind == "funding", "amount"].sum()
        metrics.loc[row.Index, "friction_usdt"] = executions.amount.sum()
    return metrics.astype({"liquidations": int, "partial_fills": int})


def assess(metrics):
    rows = metrics.set_index(["strategy", "segment", "cost_multiplier"])
    decisions = {}
    for name in VARIANTS:
        if name == BASELINE:
            continue
        reasons, deltas = [], {}
        improved = False
        for multiple in (1, 2):
            for segment in ("IS", "OOS"):
                label = f"{segment}_{multiple}x"
                cur = rows.loc[(name, segment, multiple)]
                ref = rows.loc[(BASELINE, segment, multiple)]
                if cur.liquidations != 0:
                    reasons.append(label + " liquidation")
                deltas[label] = {}
                for key in ("sharpe_daily", "calmar"):
                    delta = float(cur[key] - ref[key])
                    valid = np.isfinite(delta)
                    deltas[label][key] = delta if valid else None
                    if not valid or delta < -1e-12:
                        reasons.append(f"{label} {key}")
                    if multiple == 1 and valid and delta >= IMPROVEMENT:
                        improved = True
        if not improved:
            reasons.append("no material 1x gain")
        decisions[name] = dict(passed=not reasons, failed_checks=reasons, delta_vs_baseline=deltas)
    return decisions


def main():
    from quant_lab.exit_report import plot_diagnostics, write_report

    raw = load_market(CRYPTO_UNIVERSE)
    expected = pd.date_range(pd.Timestamp("2023-01-01", tz="UTC"), END, freq="4h", inclusive="left")
    if SPLIT != pd.Timestamp("2025-07-01", tz="UTC") or any(
        not df.index.equals(expected) or df.mark_missing.any() for df in raw.values()
    ):
        raise ValueError("Frozen 4h clock, marks or IS/OOS boundary changed")
    # Complete diagnostic work before running the locked variants on the holdout.
    training = {s: signals(df.loc[df.index < SPLIT]) for s, df in raw.items()}
    train = {name: replay(training, level, 1) for name, level in VARIANTS.items()}
    train_trades = train[BASELINE][2]
    diag = diagnostics(train_trades)
    diag["paired_effects"] = {name: paired_effects(train_trades, trades)
                              for name, (_, _, trades) in train.items() if name != BASELINE}
    frames = {s: signals(df) for s, df in raw.items()}
    tables, paths, trade_frames, event_frames = [], {}, [], []
    for multiple in (1, 2):
        results, logs = {}, {}
        reference_entries = None
        for name, level in VARIANTS.items():
            result, log, trades = replay(frames, level, multiple)
            entries = log.loc[log.kind.eq("entry"), ["symbol", "ts", "qty"]].reset_index(drop=True)
            entries["qty"] = np.sign(entries.qty)
            if multiple == 1:
                train_result, _, train_closed = train[name]
                pd.testing.assert_frame_equal(trades[trades.segment.eq("IS")], train_closed, check_exact=True)
                pd.testing.assert_series_equal(result.daily.loc[lambda s: s.index < SPLIT],
                                               train_result.daily, check_exact=True)
            if name == BASELINE:
                verify(result, run_variant(raw, carry=False, cost_multiplier=multiple)[0], multiple == 1)
                reference_entries = entries
                if multiple == 1:
                    original = trades
            elif not reference_entries.equals(entries):
                raise ValueError("Entry times diverged from the original policy")
            results[name], logs[name] = result, log
            paths[f"{name}_{multiple}x"] = result.daily
            trade_frames.append(trades.assign(strategy=name, cost_multiplier=multiple))
            event_frames.append(log.assign(strategy=name, cost_multiplier=multiple))
        tables.append(measurements(results, logs, multiple))
    metrics = pd.concat(tables, ignore_index=True)
    decisions = assess(metrics)
    summary = dict(passed=any(d["passed"] for d in decisions.values()), baseline=BASELINE,
                   frozen_daily_exact=True, frozen_daily_rows=len(paths[BASELINE + "_1x"]),
                   max_abs_daily_error=0., entry_times_identical=True, baseline_changed=False,
                   is_prefix_exact_1x=True, start="2023-01-02",
                   split=SPLIT.isoformat(), end_exclusive=END.isoformat(), thresholds_R=VARIANTS,
                   policy="Both costs: zero liquidations and no lower IS/OOS Sharpe or Calmar. "
                          "At 1x at least one gain >= 0.05.",
                   min_absolute_improvement=IMPROVEMENT, candidates=decisions, is_diagnostics=diag)
    OUT.mkdir(parents=True, exist_ok=True)
    original.to_csv(OUT / "trades_mfe_mae.csv", index=False)
    metrics.to_csv(OUT / "exit_variants_vs_baseline.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT / "daily_equity.csv", index_label="date")
    pd.concat(trade_frames, ignore_index=True).to_csv(OUT / "variant_trades.csv", index=False)
    pd.concat(event_frames, ignore_index=True).to_csv(OUT / "events.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2),
                                      encoding="utf-8")
    plot_diagnostics(original, diag, OUT / "mfe_mae_diagnostics.png")
    write_report(metrics, summary, PROJECT_ROOT / "永续CTA出场体检报告.md")
    print(metrics[["strategy", "segment", "cost_multiplier", "cagr_pct", "sharpe_daily",
                   "max_drawdown_pct", "calmar", "liquidations"]].round(4).to_string(index=False))
    print(f"Frozen daily NAV identical on {summary['frozen_daily_rows']} days. passed={summary['passed']}")
    print(OUT)


if __name__ == "__main__":
    main()
