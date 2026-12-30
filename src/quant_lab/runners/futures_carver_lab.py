"""Ablate universe and continuous sizing, then evaluate a frozen eight-contract CTA."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from quant_lab.carver_execution import CAPITAL, EVENT_COLUMNS, FuturesTape, Simulation, simulate_carver
from quant_lab.comparison import BacktestResult, comparison, performance, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_START_DATE, CRYPTO_UNIVERSE, REPORTS_DIR
from quant_lab.data.research_data import CARVER_UNIVERSE, carver_listing_evidence, futures_history
from quant_lab.runners.audit_futures_cta import RANDOM_TRIALS, SEED
from quant_lab.runners.futures_lab import CLEARANCE_FEE, FUTURES_FEE, INTERVAL, SLIPPAGE, simulate_sleeve
from quant_lab.signals.futures_cta_core import BARS_PER_DAY, CarverParameters, combine_forecast, ewmac_inputs, fit_scales

END = utc_day("2026-12-01")
SPLIT = utc_day(CRYPTO_OOS_SPLIT)
BASE = CarverParameters()
FAST_SPANS = (12, 14, 16, 18, 20)
BUFFERS = (0.05, 0.075, 0.10, 0.125, 0.15)
MIN_STRESSED_CAGR_PCT = 5
BASELINE, CANDIDATE = "binary_3", "carver_8"


def load_market(assets=CARVER_UNIVERSE) -> dict[str, pd.DataFrame]:
    start = utc_day(CRYPTO_START_DATE)
    clock = pd.date_range(start, END, freq=INTERVAL, inclusive="left")
    frames = {}
    for asset in assets:
        symbol = asset.nautilus_symbol
        execution = futures_history(symbol, "klines").reindex(clock).add_prefix("f_")
        mark = futures_history(symbol, "markPriceKlines").reindex(clock).add_prefix("m_")
        funding = futures_history(symbol, "fundingRate")
        funding = funding.loc[(funding.index >= start - pd.Timedelta(minutes=2))
                              & (funding.index < END - pd.Timedelta(minutes=2))]
        if funding.empty or max(abs(funding.index - funding.index.round(INTERVAL))) > pd.Timedelta(minutes=2):
            raise ValueError(f"{symbol}: funding settlement falls outside the 4-hour execution model")
        funding.index = funding.index.round(INTERVAL)
        spacing = funding.index.to_series().diff().dt.total_seconds().div(3600)
        if (funding.index.has_duplicates
                or not spacing.iloc[1:].eq(funding["interval_hours"].iloc[1:]).all()
                or funding.index[0] != start
                or clock[-1] >= funding.index[-1] + pd.Timedelta(hours=funding["interval_hours"].iloc[-1])
                or not np.isfinite(funding["rate"]).all()):
            raise ValueError(f"{symbol}: incomplete funding settlements")
        data = execution.join(mark)
        prices = data.drop(columns=["f_volume", "m_volume"])
        if not np.isfinite(prices.to_numpy()).all() or not prices.gt(0).all().all():
            raise ValueError(f"{symbol}: missing or invalid trade/mark candles")
        frames[symbol] = data.assign(rate=funding["rate"].reindex(clock), mark_missing=False)
    return frames


def binary_replay(data, assets) -> Simulation:
    paths, fills, orders, trades = [], [], [], []
    for asset in assets:
        symbol = asset.nautilus_symbol
        frame = data[symbol]
        # The unchanged simulator requires these columns for its unused spot leg in CTA mode.
        frame = frame.assign(s_open=frame["f_open"], s_low=frame["f_low"], s_close=frame["f_close"])
        equity, traded, events, closed = simulate_sleeve(
            symbol, frame, CAPITAL / len(assets), asset.size_precision, carry=False,
        )
        paths.append(equity)
        fills.extend(traded)
        trades.extend(closed)
        for ts, name, event, qty, amount in events:
            fee = CLEARANCE_FEE if event == "liquidation" else FUTURES_FEE + SLIPPAGE
            notional = 0.0 if event == "funding" else amount / fee
            orders.append((ts, name, event, qty, notional, amount))
    equity = pd.concat(paths, axis=1).sum(axis=1)
    if equity.index[-1].hour < 20:
        equity = equity.loc[equity.index < equity.index[-1].normalize()]
    pnl = pd.Series([x[1] for x in trades], index=pd.DatetimeIndex([x[0] for x in trades]), dtype=float).sort_index()
    result = BacktestResult(equity, pd.DatetimeIndex(sorted(fills), tz="UTC"), pnl)
    return Simulation(result, pd.DataFrame(orders, columns=EVENT_COLUMNS).sort_values("timestamp"))


def forecasts(data, assets, params):
    inputs = {a.nautilus_symbol: ewmac_inputs(data[a.nautilus_symbol]["f_close"], params.fast_span) for a in assets}
    raw = {symbol: values[0] for symbol, values in inputs.items()}
    scales = fit_scales(raw, SPLIT)
    forecast = pd.DataFrame({symbol: combine_forecast(rows, scales) for symbol, rows in raw.items()})
    vol = pd.DataFrame({symbol: values[1] for symbol, values in inputs.items()})
    return forecast, vol, scales


def activity(run: Simulation, first, last) -> dict:
    start, end = utc_day(first), utc_day(last)
    events = run.events
    events = events.loc[(events["timestamp"] >= start) & (events["timestamp"] < end + pd.Timedelta(days=1))]
    funding = events["event"].eq("funding")
    liquidation = events["event"].eq("liquidation")
    volume = events.groupby(events["timestamp"].dt.normalize())["notional_usdt"].sum()
    nav = run.result.daily.shift(1).loc[start:end]
    trade_ratio = volume.reindex(nav.index, fill_value=0) / nav
    return {
        "annual_gross_turnover_pct": float(trade_ratio.mean() * 365 * 100),
        "traded_notional_usdt": float(volume.sum()),
        "trade_cost_usdt": float(events.loc[~(funding | liquidation), "amount_usdt"].sum()),
        "net_funding_usdt": float(events.loc[funding, "amount_usdt"].sum()),
        "liquidations": int(liquidation.sum()),
    }


def comparison_with_activity(runs) -> pd.DataFrame:
    table = comparison({name: run.result for name, run in runs.items()}, CRYPTO_OOS_SPLIT, 365)
    diagnostics = [activity(runs[row.strategy], row.start, row.end) for row in table.itertuples()]
    return table.join(pd.DataFrame(diagnostics))


def compare_ablation(table: pd.DataFrame) -> pd.DataFrame:
    effects = []
    for segment, rows in table.groupby("segment"):
        score = rows.set_index("strategy")[["cagr_pct", "sharpe_daily", "max_drawdown_pct", "annual_gross_turnover_pct"]]
        binary_expansion = score.loc["binary_8"] - score.loc["binary_3"]
        carver_expansion = score.loc["carver_8"] - score.loc["carver_3"]
        for name, effect in (
            ("expansion_binary", binary_expansion), ("expansion_carver", carver_expansion),
            ("continuous_at_3", score.loc["carver_3"] - score.loc["binary_3"]),
            ("continuous_at_8", score.loc["carver_8"] - score.loc["binary_8"]),
            ("interaction", carver_expansion - binary_expansion),
        ):
            effects.append({"segment": segment, "effect": name, **effect.to_dict()})
    return pd.DataFrame(effects)


def sensitivity(data, folder) -> dict:
    insample = {symbol: frame.loc[frame.index < SPLIT] for symbol, frame in data.items()}
    tape = FuturesTape.build(CARVER_UNIVERSE, insample)
    rows = []
    for fast in FAST_SPANS:
        forecast, vol, _ = forecasts(insample, CARVER_UNIVERSE, replace(BASE, fast_span=fast))
        for inertia in BUFFERS:
            params = replace(BASE, fast_span=fast, inertia=inertia)
            run = simulate_carver(tape, forecast.to_numpy(), vol.to_numpy(), params)
            rows.append({"fast_span": fast, "inertia": inertia, **performance(run.result.returns, 365)})
    pd.DataFrame(rows).to_csv(folder / "is_sensitivity.csv", index=False)
    table = pd.DataFrame(rows).pivot(index="fast_span", columns="inertia", values="sharpe_daily")
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    limit = max(1, float(np.abs(table.to_numpy()).max()))
    im = ax.imshow(table, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(xticks=range(len(BUFFERS)), xticklabels=[f"{x:.1%}" for x in BUFFERS], xlabel="Inertia threshold",
           yticks=range(len(FAST_SPANS)), yticklabels=FAST_SPANS, ylabel="Fastest EWMAC span (4h bars)",
           title="Eight-contract continuous CTA | IS daily Sharpe")
    for i, j in product(range(len(FAST_SPANS)), range(len(BUFFERS))):
        value = table.iloc[i, j]
        ax.text(j, i, f"{value:.2f}", va="center", ha="center",
                color="white" if abs(value) > 0.65 * limit else "black")
    ax.scatter(2, 2, s=900, marker="s", facecolors="none", edgecolors="#e8a000", linewidths=2)
    fig.colorbar(im, ax=ax, label="Annualized daily Sharpe")
    fig.savefig(folder / "is_sensitivity.png", dpi=150)
    plt.close(fig)
    return {"cases": len(rows), "positive_cases": int((table > 0).to_numpy().sum()),
            "grid_min": float(table.to_numpy().min()), "grid_max": float(table.to_numpy().max()),
            "grid_median": float(np.median(table.to_numpy())), "default": float(table.loc[BASE.fast_span, BASE.inertia]),
            "local_min": float(table.iloc[1:4, 1:4].to_numpy().min()), "local_max": float(table.iloc[1:4, 1:4].to_numpy().max())}


def random_controls(tape, forecast, vol, observed, folder) -> dict:
    oos = tape.index >= SPLIT
    days, partial = divmod(int(oos.sum()), BARS_PER_DAY)
    if partial or tape.index[oos][0] != SPLIT:
        raise ValueError("Random controls need complete UTC days")
    offsets = np.random.default_rng(SEED).choice(np.arange(1, days), size=RANDOM_TRIALS, replace=False)
    values = forecast.copy()
    rows = []
    for trial, offset in enumerate(offsets, 1):
        values[oos] = np.roll(forecast[oos], int(offset) * BARS_PER_DAY, axis=0)
        replay = simulate_carver(tape, values, vol, BASE)
        returns = replay.result.returns.loc[SPLIT:]
        rows.append({"trial": trial, "offset_utc_days": int(offset), **performance(returns, 365),
                     "fills": int((replay.result.fills.normalize() >= SPLIT).sum()),
                     **activity(replay, returns.index[0], returns.index[-1])})
        if trial % 25 == 0:
            print(f"Random controls {trial}/{RANDOM_TRIALS}", flush=True)
    trials = pd.DataFrame(rows)
    scores = trials["sharpe_daily"]
    if not np.isfinite(scores).all() or not np.isfinite(observed):
        raise ValueError("Undefined Sharpe in random controls")
    exceedances = int(scores.ge(observed).sum())
    trials.to_csv(folder / "random_signals_100.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.hist(scores, bins=16, color="#6c93b0", edgecolor="white")
    ax.axvline(observed, color="#b3472d", label=f"Eight-contract Carver: {observed:.2f}")
    ax.axvline(scores.quantile(.95), linestyle="--", color="#223f57", label="Random controls: 95th percentile")
    ax.set(title="OOS forecast circular-shift controls", xlabel="Annualized daily Sharpe", ylabel="Runs")
    ax.legend()
    fig.savefig(folder / "random_signals.png", dpi=150)
    plt.close(fig)
    return {"seed": SEED, "trials": len(trials), "exceedances": exceedances, "observed": float(observed),
            "median": float(scores.median()), "p95": float(scores.quantile(.95)),
            "empirical_one_sided_p": (exceedances + 1) / (len(trials) + 1)}


def gate(ablation, costs, monte_carlo) -> dict:
    oos = ablation.loc[ablation["segment"].eq("OOS")].set_index("strategy")
    stressed = costs.loc[costs["segment"].eq("OOS")].set_index("strategy")
    candidate_turnover = float(oos.loc[CANDIDATE, "annual_gross_turnover_pct"])
    baseline_turnover = float(oos.loc[BASELINE, "annual_gross_turnover_pct"])
    liquidations = int(costs["liquidations"].max())
    cagr = float(stressed.loc["carver_8_2x", "cagr_pct"])
    p = monte_carlo["empirical_one_sided_p"]
    checks = {"zero_liquidations_at_all_costs": liquidations == 0, "oos_turnover_not_higher": candidate_turnover <= baseline_turnover,
              "oos_2x_cagr_at_least_5_pct": cagr >= MIN_STRESSED_CAGR_PCT, "random_shift_p_below_0_05": p < .05}
    return {"passed": all(checks.values()), "checks": checks, "full_sample_liquidations_max_by_segment": liquidations,
            "candidate_oos_annual_turnover_pct": candidate_turnover, "baseline_oos_annual_turnover_pct": baseline_turnover,
            "oos_2x_cagr_pct": cagr, "empirical_one_sided_p": p}


def run_qualified_portfolio(candidate: BacktestResult, folder) -> None:
    from quant_lab.runners.audit_baselines import load_baseline_result
    from quant_lab.runners.portfolio_lab import ALLOCATION_METHODS, allocate, fx_in_usd

    folder = folder / "qualified_two_leg"
    folder.mkdir(exist_ok=True)
    etf = load_baseline_result("etf")
    nav = candidate.daily.loc[:etf.daily.index[-1]]
    fx_nav = fx_in_usd(etf.daily, nav.index)
    daily = pd.DataFrame({"carver_8": nav, "legacy_etf_rotation_usd": fx_nav})
    runs = {"carver_8": candidate, "legacy_etf_rotation_usd": BacktestResult(fx_nav, etf.fills)}
    for method in ALLOCATION_METHODS:
        runs[method], weights = allocate(daily, method)
        weights.to_csv(folder / f"{method}_weights.csv", index=False)
    comparison(runs, CRYPTO_OOS_SPLIT, 365).to_csv(folder / "baseline_vs_new.csv", index=False)
    aligned = pd.DataFrame({name: result.daily for name, result in runs.items()}).dropna()
    aligned.div(aligned.iloc[0]).to_csv(folder / "daily_equity_usd.csv", index_label="date")
    daily.pct_change(fill_method=None).loc[SPLIT:].corr().to_csv(folder / "correlation_oos.csv")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    folder = REPORTS_DIR / "futures_carver"
    folder.mkdir(parents=True, exist_ok=True)
    carver_listing_evidence().to_csv(folder / "universe_eligibility.csv", index=False)
    data = load_market()
    runs = {BASELINE: binary_replay(data, CRYPTO_UNIVERSE), "binary_8": binary_replay(data, CARVER_UNIVERSE)}
    all_scales = []
    for name, assets in (("carver_3", CRYPTO_UNIVERSE), (CANDIDATE, CARVER_UNIVERSE)):
        tape = FuturesTape.build(assets, data)
        forecast, vol, scales = forecasts(data, assets, BASE)
        all_scales.append(scales.rename(name))
        runs[name] = simulate_carver(tape, forecast.to_numpy(), vol.to_numpy(), BASE)
        forecast.to_csv(folder / f"{name}_forecasts.csv", index_label="timestamp")
    pd.concat(all_scales, axis=1).to_csv(folder / "is_forecast_scales.csv", index_label="horizon")
    for name, run in runs.items():
        run.events.to_csv(folder / f"{name}_events.csv", index=False)
    ablation = comparison_with_activity(runs)
    ablation.to_csv(folder / "baseline_vs_new.csv", index=False)
    compare_ablation(ablation).to_csv(folder / "ablation_effects.csv", index=False)
    pd.DataFrame({name: run.result.daily for name, run in runs.items()}).to_csv(folder / "daily_equity.csv", index_label="date")
    print(ablation.loc[ablation["segment"].eq("OOS"), ["strategy", "cagr_pct", "sharpe_daily",
                   "annual_gross_turnover_pct", "liquidations"]].to_string(index=False), flush=True)

    forecast_values, volatility_values = forecast.to_numpy(), vol.to_numpy()
    stress = {"carver_8_1x": runs[CANDIDATE]}
    for multiple in (2, 3):
        stress[f"carver_8_{multiple}x"] = simulate_carver(tape, forecast_values, volatility_values, BASE, multiple)
    costs = comparison_with_activity(stress)
    costs.to_csv(folder / "cost_stress.csv", index=False)
    grid = sensitivity(data, folder)
    observed = float(ablation.loc[ablation["segment"].eq("OOS") & ablation["strategy"].eq(CANDIDATE), "sharpe_daily"].iloc[0])
    placebo = random_controls(tape, forecast_values, volatility_values, observed, folder)
    decision = gate(ablation, costs, placebo)
    outcome = {"sensitivity": grid, "monte_carlo": placebo, "promotion": decision}
    if decision["passed"]:
        run_qualified_portfolio(runs[CANDIDATE].result, folder)
    (folder / "summary.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()
