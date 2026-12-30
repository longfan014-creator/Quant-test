"""Purged ten-session industry ETF study with a frozen macro defense rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from quant_lab.comparison import comparison, daily_sharpe, utc_day
from quant_lab.config import ETF_OOS_SPLIT, ETF_SAFE_ASSET, REPORTS_DIR
from quant_lab.data.hithink_features import asof_feature_panels
from quant_lab.data.store import MarketStore
from quant_lab.runners.audit_baselines import BaselineMarket, load_baseline_result
from quant_lab.runners.factor_lab import (
    FEATURES, REBALANCE_DAYS, SIDE_COST, TRAIN_DAYS, features_at_close, load_panel,
    make_panel, rolling_predictions, rotation,
)
from quant_lab.signals.industry_etf import BREADTH_LIMIT, HORIZON, industry_features, macro_gate, relative_panel

SPLIT = utc_day(ETF_OOS_SPLIT)
FIRST_SIGNAL = utc_day("2021-01-27")
ANCHOR = "old_industry_lightgbm"
MASTER = "relative_ridge"
MODELS = ("equal_rank", MASTER, "relative_shallow_lightgbm")
BOOTSTRAP_DRAWS, BOOTSTRAP_BLOCK, SEED = 2000, 20, 42
RIDGE_ALPHA = 10.0
TREE = {"objective": "regression", "max_depth": 2, "num_leaves": 4, "min_data_in_leaf": 200,
        "learning_rate": .03, "lambda_l2": 10, "seed": SEED, "num_threads": 2,
        "verbosity": -1, "deterministic": True, "force_col_wise": True}
TREE_ROUNDS = 40


def market_inputs():
    opening, closing = load_panel()
    old_nav = pd.read_csv(REPORTS_DIR / "factors" / "daily_equity.csv", usecols=["date", "lightgbm"])
    old_nav = old_nav.set_index(pd.to_datetime(old_nav["date"], utc=True))["lightgbm"].dropna()
    days = opening.index[opening.index <= old_nav.index[-1]]
    opening, closing = opening.loc[days], closing.loc[days]
    symbols = closing.columns.drop(ETF_SAFE_ASSET)
    store = MarketStore()
    try:
        broad = store.load_etf("510300")["close"]
        amounts = {}
        for symbol in symbols:
            amount = store.load_etf(symbol, include_amount=True)["amount"]
            amounts[symbol] = amount.set_axis(amount.index.normalize())
    finally:
        store.close()
    broad = broad.set_axis(broad.index.normalize()).reindex(days)
    return opening, closing, broad, pd.DataFrame(amounts).reindex(days), old_nav


def rolling_models(panel: pd.DataFrame, dates: pd.DatetimeIndex):
    """Fit only on dated decisions whose ten-session labels finished before prediction."""
    x_columns = [name for name in panel.columns if name not in {"target", "gross", "label_entry", "label_exit"}]
    cadence = decision_dates(dates)
    dated = panel.index.get_level_values("date")
    eligible = panel.loc[dated.isin(cadence)]
    sampled = eligible.index.get_level_values("date")
    preds, windows = [], []
    test_dates = cadence[cadence >= FIRST_SIGNAL]
    for date in test_dates:
        location = dates.get_loc(date)
        start = dates[max(0, location - TRAIN_DAYS)]
        training = eligible.loc[(sampled >= start) & (sampled < date) & (eligible["label_exit"] < date)].dropna(subset=["target"])
        test = eligible.loc[sampled == date, x_columns]
        if len(training) < 400 or test.empty:
            raise ValueError(f"Insufficient model history on {date.date()}: {len(training)} train, {len(test)} predict")
        x = training[x_columns].to_numpy()
        target = training["target"].to_numpy()
        center = x.mean(axis=0)
        centered = x - center
        ridge = np.linalg.solve(centered.T @ centered + RIDGE_ALPHA * np.eye(len(x_columns)),
                                centered.T @ (target - target.mean()))
        model = lgb.train(TREE, lgb.Dataset(training[x_columns], label=target), num_boost_round=TREE_ROUNDS)
        preds.append(pd.DataFrame({
            "equal_rank": test.mean(axis=1),
            MASTER: (test.to_numpy() - center) @ ridge + target.mean(),
            "relative_shallow_lightgbm": model.predict(test, num_threads=2),
        }, index=test.index))
        train_dates = training.index.get_level_values("date")
        windows.append({"prediction_date": date, "train_first_signal": train_dates.min(), "train_last_signal": train_dates.max(),
                        "max_label_exit": training["label_exit"].max(), "training_rows": len(training),
                        "distinct_training_dates": train_dates.nunique(), "prediction_rows": len(test)})
    return pd.concat(preds), pd.DataFrame(windows), test_dates


def decision_dates(dates):
    anchor = dates.get_loc(FIRST_SIGNAL)
    return dates[(np.arange(len(dates)) - anchor) % REBALANCE_DAYS == 0]


def check_hithink_coverage(baseline, external, dates, output):
    """Keep exactly the OHLCV model's eligible universe and 10-session cadence."""
    first_train = dates[max(0, dates.get_loc(FIRST_SIGNAL) - TRAIN_DAYS)]
    cadence = decision_dates(dates)
    required = baseline.index[baseline.index.get_level_values("date").isin(cadence[cadence >= first_train])]
    required_dates = required.get_level_values("date")
    segments = np.select([required_dates < FIRST_SIGNAL, required_dates < SPLIT], ["pre_IS", "IS"], default="OOS")
    rows = []
    for factor, values in external.items():
        matched = values.rename_axis(index="date", columns="symbol").stack().reindex(required)
        for segment in ("pre_IS", "IS", "OOS"):
            expected = matched.loc[segments == segment]
            known = expected.dropna()
            missing = expected.index[expected.isna()]
            rows.append({
                "factor": factor, "segment": segment, "required_cells": len(expected),
                "available_cells": len(known), "first_available_signal": known.index.get_level_values("date").min(),
                "last_available_signal": known.index.get_level_values("date").max(),
                "first_missing_signal": missing.get_level_values("date").min(),
            })
    report = pd.DataFrame(rows)
    covered = report["required_cells"].eq(report["available_cells"]).groupby(report["factor"]).all()
    report["admitted"] = report["factor"].map(covered)
    report.to_csv(output, index=False)
    if not covered.any():
        raise ValueError(f"HiThink PIT coverage is insufficient for a same-universe IS/OOS comparison. See {output}")
    return {factor: values for factor, values in external.items() if covered[factor]}


def forecast_rank_ic(forecast, panel):
    labels = panel.loc[forecast.index, ["target", "label_exit"]]
    rows = []
    for date, rows_at_date in forecast.join(labels).groupby(level="date"):
        valid = rows_at_date.dropna(subset=["target", "label_exit"])
        if len(valid) < 10 or date < SPLIT <= valid["label_exit"].iloc[0]:
            continue
        for model in MODELS:
            rows.append({"segment": "IS" if date < SPLIT else "OOS", "strategy": model,
                         "rank_ic": valid[model].corr(valid["target"], method="spearman")})
    return pd.DataFrame(rows).groupby(["segment", "strategy"]).agg(
        forecast_rank_ic=("rank_ic", "mean"), rank_ic_windows=("rank_ic", "count")).reset_index()


def compare_hithink(folder, base_results, extended_results, baseline_forecast, forecast, panel):
    files = {}
    for name, results, scores in (("ohlcv", base_results, baseline_forecast),
                                  ("hithink", extended_results, forecast)):
        metrics = comparison({model: results[model] for model in MODELS}, ETF_OOS_SPLIT, 252)
        files[name] = metrics.merge(forecast_rank_ic(scores, panel), on=["strategy", "segment"], validate="one_to_one")
    pairs = files["ohlcv"].merge(files["hithink"], on=["strategy", "segment", "start", "end", "days_observed"],
                                suffixes=("_ohlcv", "_hithink"), validate="one_to_one")
    if len(pairs) != len(MODELS) * 2:
        raise ValueError("OHLCV and HiThink evaluation periods differ")
    for column in ("forecast_rank_ic", "net_return_pct", "sharpe_daily"):
        pairs[f"{column}_delta"] = pairs[f"{column}_hithink"] - pairs[f"{column}_ohlcv"]
    pairs["per_side_bps"] = SIDE_COST * 1e4
    pairs.to_csv(folder / "ohlcv_vs_hithink.csv", index=False)


def diagnostics(raw, panel, dates, folder):
    records, cohorts = [], []
    previous = {}
    for date in dates:
        try:
            cut = panel.xs(date, level="date")
        except KeyError:
            continue
        expiry = cut["label_exit"].iloc[0]
        if pd.isna(expiry) or (date < SPLIT <= expiry):
            continue
        segment = "IS" if date < SPLIT else "OOS"
        for name, frame in raw.items():
            signal = frame.loc[date, cut.index].sort_values(kind="stable")
            joined = pd.concat([signal.rename("factor"), cut[["target", "gross"]]], axis=1).loc[signal.index]
            pairs = joined[["factor", "target"]].dropna()
            if len(pairs) < 10:
                continue
            records.append({"date": date, "label_exit": expiry, "segment": segment, "factor": name, "n": len(pairs),
                            "ic": pairs["factor"].corr(pairs["target"]),
                            "rank_ic": pairs["factor"].corr(pairs["target"], method="spearman")})
            for layer, rows in enumerate(np.array_split(np.arange(len(joined)), 5), 1):
                group = joined.iloc[rows]
                now = dict.fromkeys(group.index, 1 / len(group))
                key = (segment, name, layer)
                old = previous.get(key, {})
                gross_turnover = sum(abs(now.get(s, 0) - old.get(s, 0)) for s in now.keys() | old.keys())
                previous[key] = now
                absolute = group["gross"].mean(skipna=False)
                relative = group["target"].mean(skipna=False)
                cohorts.append({"date": date, "segment": segment, "factor": name, "quintile": layer,
                                "gross_return": absolute, "gross_excess": relative,
                                "net_return": absolute - SIDE_COST * gross_turnover,
                                "net_excess": relative - SIDE_COST * gross_turnover, "turnover_one_way": gross_turnover / 2})
    ic = pd.DataFrame(records)
    if ic.empty:
        raise ValueError("No complete factor diagnostic windows")
    ic.to_csv(folder / "factor_ic.csv", index=False)
    ratio = lambda values: values.mean() / values.std() if values.std() > 0 else np.nan
    summary = ic.groupby(["segment", "factor"]).agg(
        ic=("ic", "mean"), rank_ic=("rank_ic", "mean"), icir=("ic", ratio),
        rank_icir=("rank_ic", ratio), observations=("rank_ic", "count"),
    )
    summary.to_csv(folder / "factor_summary.csv")
    layers = pd.DataFrame(cohorts)
    layers.to_csv(folder / "quintile_windows.csv", index=False)
    layers.groupby(["segment", "factor", "quintile"]).agg(
        net_return=("net_return", "mean"), net_excess=("net_excess", "mean"),
        turnover_one_way=("turnover_one_way", "mean"), observations=("net_return", "count"),
    ).to_csv(folder / "quintile_summary.csv")
    return summary


def paired_sharpe(returns: pd.DataFrame, folder):
    output = []
    for segment, sample in (("IS", returns.loc[returns.index < SPLIT]), ("OOS", returns.loc[returns.index >= SPLIT])):
        rng = np.random.default_rng(SEED)
        size = len(sample)
        starts = rng.integers(0, size, size=(BOOTSTRAP_DRAWS, (size + BOOTSTRAP_BLOCK - 1) // BOOTSTRAP_BLOCK))
        indices = ((starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK)) % size).reshape(BOOTSTRAP_DRAWS, -1)[:, :size]
        reference = sample[ANCHOR].to_numpy()[indices]
        benchmark = reference.mean(axis=1) / reference.std(axis=1, ddof=1) * np.sqrt(252)
        for name in ("old_lightgbm_macro_only", *MODELS):
            values = sample[name].to_numpy()[indices]
            differences = values.mean(axis=1) / values.std(axis=1, ddof=1) * np.sqrt(252) - benchmark
            lower, upper = np.quantile(differences, [.025, .975])
            output.append({"segment": segment, "strategy": name,
                           "sharpe_delta": daily_sharpe(sample[name], 252) - daily_sharpe(sample[ANCHOR], 252),
                           "ci_95_low": lower, "ci_95_high": upper, "significant_positive": bool(lower > 0),
                           "paired_days": size})
    results = pd.DataFrame(output)
    results.to_csv(folder / "sharpe_paired_bootstrap.csv", index=False)
    return results


def plot_nav(daily, folder):
    normalized = daily / daily.iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained", sharex=True)
    normalized.plot(ax=axes[0], title="Industry ETF defensive ablation | net NAV")
    (100 * (normalized / normalized.cummax() - 1)).plot(ax=axes[1], legend=False, ylabel="Drawdown (%)")
    for ax in axes:
        ax.axvline(SPLIT, linestyle="--", linewidth=1, color="gray")
    fig.savefig(folder / "ablation_nav.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hithink-pit", type=Path, help="Optional ETF-mapped Parquet with explicit publication timestamps")
    parser.add_argument("--report-dir", type=Path, help="Optional output directory for an isolated comparison")
    args = parser.parse_args()
    folder = args.report_dir or REPORTS_DIR / ("factors_defensive_hithink" if args.hithink_pit else "factors_defensive")
    folder.mkdir(parents=True, exist_ok=True)
    opening, closing, broad, amount, frozen = market_inputs()
    c = closing.drop(columns=ETF_SAFE_ASSET)
    raw = industry_features(c, amount, broad)
    new_names = list(raw)
    baseline_panel = relative_panel(raw, opening[c.columns])
    panel = baseline_panel
    admitted = {}
    if args.hithink_pit:
        external = asof_feature_panels(args.hithink_pit, opening.index, c.columns)
        admitted = check_hithink_coverage(baseline_panel, external, opening.index, folder / "hithink_coverage.csv")
        raw.update(admitted)
        panel = relative_panel(raw, opening[c.columns])
    old_x = features_at_close(closing)
    legacy_scores, legacy_windows = rolling_predictions(make_panel(old_x, opening), opening.index, {"lightgbm": FEATURES})
    legacy_windows.to_csv(folder / "legacy_training_windows.csv", index=False)
    if legacy_scores.index.get_level_values("date").min() != FIRST_SIGNAL:
        raise ValueError("First legacy decision day differs from the frozen ablation")
    vol = (-old_x["low_volatility_20"]).clip(lower=.05)
    rule = (old_x["momentum_20"] + old_x["momentum_60"]) / (2 * vol)
    local_gate = (rule > 0) & (old_x["trend_distance_60"] > 0)
    risk = macro_gate(c, broad)
    risk.to_csv(folder / "market_breadth.csv", index_label="date")
    risk_on = risk["risk_on"]
    scores_old = legacy_scores["lightgbm"].unstack().reindex(opening.index)
    frozen_result, legacy_turnover = rotation(scores_old, local_gate, vol, opening, closing, FIRST_SIGNAL)
    if not frozen.index.equals(frozen_result.daily.index):
        raise ValueError("Reproduced LightGBM dates differ from the frozen report")
    np.testing.assert_allclose(frozen_result.daily, frozen, atol=1e-12, rtol=1e-10)
    print("Frozen industry LightGBM reproduced", flush=True)
    forecast, windows, signals = rolling_models(panel, opening.index)
    windows.to_csv(folder / "training_windows.csv", index=False)
    forecast.to_csv(folder / "forecasts.csv")
    if not windows["max_label_exit"].lt(windows["prediction_date"]).all():
        raise ValueError("Label exit leaks past a prediction date")
    forecast_rank_ic(forecast, panel).to_csv(folder / "forecast_rank_ic.csv", index=False)
    factor_summary = diagnostics(raw, panel, signals, folder)
    ranked = panel[list(raw)]
    legacy_ranks = pd.concat({f"legacy_{name}": value.rank(axis=1, pct=True).stack()
                              for name, value in old_x.items()}, axis=1)
    legacy_ranks.index.names = ranked.index.names
    pd.concat([ranked, legacy_ranks], axis=1).loc[
        lambda d: (d.index.get_level_values(0) >= FIRST_SIGNAL) & (d.index.get_level_values(0) < SPLIT)
    ].corr(method="spearman").to_csv(folder / "is_feature_correlations.csv")

    results, turnover = {ANCHOR: frozen_result}, {ANCHOR: legacy_turnover}
    scores = {"old_lightgbm_macro_only": scores_old,
              **{name: forecast[name].unstack().reindex(opening.index) for name in MODELS}}
    for name, score in scores.items():
        results[name], turnover[name] = rotation(score, local_gate, vol, opening, closing, FIRST_SIGNAL, market_risk_on=risk_on)
    if args.hithink_pit:
        baseline_forecast, baseline_windows, _ = rolling_models(baseline_panel, opening.index)
        pd.testing.assert_index_equal(baseline_forecast.index, forecast.index)
        pd.testing.assert_frame_equal(baseline_windows, windows)
        base_results = {}
        for name in MODELS:
            score = baseline_forecast[name].unstack().reindex(opening.index)
            base_results[name], _ = rotation(score, local_gate, vol, opening, closing, FIRST_SIGNAL,
                                             market_risk_on=risk_on)
            pd.testing.assert_index_equal(base_results[name].daily.index, results[name].daily.index)
        compare_hithink(folder, base_results, results, baseline_forecast, forecast, baseline_panel)
    results["original_six_etf"] = load_baseline_result("etf")
    results["six_etf_matched_cost"] = BaselineMarket.load("etf", etf_commission="0.00065").run(slippage_probability=0.0)
    metrics = comparison(results, ETF_OOS_SPLIT, 252)
    metrics.insert(0, "stage", metrics["strategy"].map({ANCHOR: 1, "old_lightgbm_macro_only": 2,
                   **dict.fromkeys(MODELS, 3), "original_six_etf": 4, "six_etf_matched_cost": 4}))
    metrics["per_side_bps"] = metrics["strategy"].map(lambda name: np.nan if name == "original_six_etf" else 6.5)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    pd.concat([value.assign(strategy=name) for name, value in turnover.items()]).to_csv(folder / "turnover.csv", index=False)
    daily = pd.DataFrame({name: result.daily for name, result in results.items()}).dropna()
    daily.to_csv(folder / "daily_equity.csv", index_label="date")
    plot_nav(daily, folder)
    significance = paired_sharpe(daily.pct_change(fill_method=None).dropna(), folder)
    ic = factor_summary["rank_ic"].unstack("segment").reindex(new_names)
    consistent = list(ic.index[ic["IS"].gt(0) & ic["OOS"].gt(0)])
    primary = metrics.loc[metrics["strategy"].eq(MASTER)].set_index("segment")
    ci = significance.loc[significance["strategy"].eq(MASTER)].set_index("segment")
    checks = {"strict_label_exits": True, "is_drawdown_within_25_pct": bool(primary.at["IS", "max_drawdown_pct"] >= -25),
              "at_least_two_positive_rank_ic_both_periods": len(consistent) >= 2,
              "positive_net_in_both_periods": bool(primary["net_return_pct"].gt(0).all()),
              "significant_sharpe_gain_in_both_periods": bool(ci["significant_positive"].all())}
    summary = {"primary": MASTER, "risk_off_breadth": BREADTH_LIMIT, "block_days": BOOTSTRAP_BLOCK,
               "bootstrap_draws": BOOTSTRAP_DRAWS, "positive_rank_ic_in_both": consistent,
               "passed": all(checks.values()), "checks": checks}
    if args.hithink_pit:
        summary["hithink_admitted_factors"] = list(admitted)
    (folder / "acceptance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics[["stage", "strategy", "segment", "net_return_pct", "sharpe_daily", "max_drawdown_pct"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
