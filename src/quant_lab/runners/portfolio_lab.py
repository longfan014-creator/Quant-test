"""Cross-market USD portfolio of perpetual CTA and legacy six-ETF rotation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from quant_lab.comparison import BacktestResult, comparison, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, DATA_DIR, REPORTS_DIR
from quant_lab.runners.audit_baselines import load_baseline_result

LOOKBACK = 90
ALLOC_COST = 0.0005
VOL_FLOOR = 0.02 / np.sqrt(365)
COMPONENTS = ("long_short_futures_cta", "legacy_etf_rotation_usd")
ALLOCATION_METHODS = ("equal_weight", "inverse_vol", "risk_parity")


def fx_in_usd(etf: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    fx = pd.read_parquet(DATA_DIR / "dexchus.parquet").set_index("date")["cny_per_usd"].sort_index()
    # Use up to the prior observation date, with calendar carry on holidays/weekends.
    fx.index += pd.Timedelta(days=1)
    aligned_fx = fx.reindex(index, method="ffill", tolerance=pd.Timedelta(days=7))
    aligned_etf = etf.reindex(index, method="ffill", tolerance=pd.Timedelta(days=14))
    if aligned_fx.isna().any() or aligned_etf.isna().any():
        raise ValueError("ETF or DEXCHUS gap exceeds the maximum allowed price carry")
    return aligned_etf / aligned_fx


def target_weights(history: pd.DataFrame, method: str) -> np.ndarray:
    size = len(history.columns)
    if method == "equal_weight":
        return np.full(size, 1 / size)
    cov = history.cov().to_numpy()
    vols = np.sqrt(np.diag(cov)).clip(min=VOL_FLOOR)
    inv = (1 / vols) / (1 / vols).sum()
    # For two equal risk budgets the covariance cross term is identical on each side.
    if method == "inverse_vol" or (method == "risk_parity" and size == 2):
        return inv
    variances = vols ** 2
    # Shrink noisy sample correlations toward zero and floor uninvestably tiny vol.
    cov = 0.8 * cov + np.diag(variances - 0.8 * np.diag(cov))
    scaled = cov / np.median(variances)
    budget = np.full(size, 1 / size)
    scale_weights = np.sqrt(budget / np.diag(scaled))
    for _ in range(500):
        for i in range(size):
            diagonal = scaled[i, i]
            cross = scaled[i] @ scale_weights - diagonal * scale_weights[i]
            root = np.sqrt(cross ** 2 + 4 * diagonal * budget[i])
            scale_weights[i] = (root - cross) / (2 * diagonal)
        contribution = scale_weights * (scaled @ scale_weights)
        if np.max(np.abs(contribution - budget)) < 1e-8:
            return scale_weights / scale_weights.sum()
    raise RuntimeError("Risk parity coordinate descent did not converge")


def allocate(daily: pd.DataFrame, method: str):
    observations = daily.pct_change(fill_method=None).dropna()
    if len(observations) < LOOKBACK + 30:
        raise ValueError("Insufficient overlapping history for the allocation")
    first = observations.index[LOOKBACK - 1]
    values = np.zeros(len(observations.columns))
    fills = []
    path = [(first, 1.0)]
    allocations = []
    for i in range(LOOKBACK, len(observations)):
        date = observations.index[i]
        previous_day = observations.index[i - 1]
        capital = values.sum() if i > LOOKBACK else 1.0
        if i == LOOKBACK or previous_day.month != date.month:
            history = observations.iloc[i - LOOKBACK:i]
            weights = target_weights(history, method)
            # Compare target to drifted weights. The sum of buys and sells is charged.
            traded = np.abs(weights * capital - values)
            capital -= traded.sum() * ALLOC_COST
            values = weights * capital
            fills.extend([date] * np.count_nonzero(traded > 1e-12))
            allocations.append({
                "effective_date": date, "last_input_date": previous_day, "gross_turnover": traded.sum() / (capital + traded.sum() * ALLOC_COST),
                **dict(zip(observations.columns, weights)),
            })
        values *= 1 + observations.iloc[i].to_numpy()
        path.append((date, values.sum()))
    return BacktestResult(pd.Series(dict(path)), pd.DatetimeIndex(fills, tz="UTC")), pd.DataFrame(allocations)


def main() -> None:
    folder = REPORTS_DIR / "portfolio_two_leg"
    folder.mkdir(parents=True, exist_ok=True)
    futures_folder = REPORTS_DIR / "futures"
    cta, etf_usd = COMPONENTS
    daily = pd.read_csv(futures_folder / f"{cta}_daily.csv").rename(columns={"equity": cta})
    daily = daily.set_index(pd.to_datetime(daily.pop("date"), utc=True))
    if not daily.index.equals(pd.date_range(daily.index[0], daily.index[-1], freq="D")):
        raise ValueError("Crypto daily NAV has missing dates")
    etf = load_baseline_result("etf")
    end = min(etf.daily.index[-1], daily.index[-1])
    daily = daily.loc[:end].copy()
    daily[etf_usd] = fx_in_usd(etf.daily, daily.index)
    fill_csv = pd.read_csv(futures_folder / f"{cta}_fills.csv")
    singles = {cta: pd.DatetimeIndex(pd.to_datetime(fill_csv["timestamp"], utc=True)), etf_usd: etf.fills}
    results = {name: BacktestResult(daily[name], fills) for name, fills in singles.items()}
    for method in ALLOCATION_METHODS:
        results[method], allocations = allocate(daily, method)
        allocations.to_csv(folder / f"{method}_weights.csv", index=False)
    metrics = comparison(results, CRYPTO_OOS_SPLIT, 365)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    prior_report = REPORTS_DIR / "portfolio" / "baseline_vs_new.csv"
    if prior_report.is_file():
        prior = pd.read_csv(prior_report)
        current = metrics.loc[metrics["strategy"].isin(ALLOCATION_METHODS)].copy()
        current[["start", "end"]] = current[["start", "end"]].astype(str)
        keys = ["strategy", "segment", "start", "end", "days_observed"]
        matched_prior = prior[current.columns].merge(current[keys], on=keys)
        matched_current = current.merge(matched_prior[keys], on=keys)
        pd.concat([
            matched_prior.assign(portfolio="prior_three_leg"),
            matched_current.assign(portfolio="current_two_leg"),
        ], ignore_index=True).to_csv(folder / "prior_vs_current_allocations.csv", index=False)
    aligned = pd.DataFrame({name: result.daily for name, result in results.items()}).dropna()
    aligned = aligned / aligned.iloc[0]
    aligned.to_csv(folder / "daily_equity_usd.csv", index_label="date")
    correlations = aligned[list(singles)].pct_change(fill_method=None).dropna()
    correlations.corr().to_csv(folder / "correlation_full.csv")
    correlations.loc[utc_day(CRYPTO_OOS_SPLIT):].corr().to_csv(folder / "correlation_oos.csv")
    correlations[cta].rolling(LOOKBACK).corr(correlations[etf_usd]).rename("rolling_90d_correlation").to_csv(
        folder / "rolling_correlation.csv", index_label="date",
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained", sharex=True)
    # The two risk allocations have exactly the same weights in the two-leg case.
    plotted = aligned.drop(columns="inverse_vol").rename(columns={"risk_parity": "inverse_vol / risk_parity"})
    plotted.plot(ax=axes[0], title="Two-leg cross-market portfolio NAV (USD equivalent)")
    (plotted / plotted.cummax() - 1).mul(100).plot(ax=axes[1], legend=False, ylabel="Drawdown (%)")
    for ax in axes:
        ax.axvline(utc_day(CRYPTO_OOS_SPLIT), color="grey", linestyle="--")
    fig.savefig(folder / "portfolio.png", dpi=150)
    plt.close(fig)
    print(metrics.loc[metrics["segment"].eq("OOS"),
                      ["strategy", "sharpe_daily", "max_drawdown_pct", "underwater_days"]].to_string(index=False))


if __name__ == "__main__":
    main()
