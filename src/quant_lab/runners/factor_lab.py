"""Rolling industry-ETF factor tests and out-of-sample net strategy comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from quant_lab.comparison import BacktestResult, comparison, utc_day
from quant_lab.config import ETF_OOS_SPLIT, ETF_SAFE_ASSET, REPORTS_DIR
from quant_lab.data.research_data import INDUSTRY_ETFS
from quant_lab.data.store import MarketStore
from quant_lab.runners.audit_baselines import load_baseline_result

FEATURES = ("momentum_20", "momentum_60", "trend_distance_60", "low_volatility_20", "reversal_5")
HORIZON, TRAIN_DAYS, REFIT_DAYS = 5, 504, 21
TOP_K, REBALANCE_DAYS = 2, 10
SIDE_COST = 0.00015 + 0.0005  # commission plus modeled execution slippage per side


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = MarketStore()
    try:
        series = {asset.code: store.load_etf(asset.code) for asset in INDUSTRY_ETFS}
        series[ETF_SAFE_ASSET] = store.load_etf(ETF_SAFE_ASSET)
    finally:
        store.close()
    missing = [symbol for symbol, frame in series.items() if frame.empty]
    if missing:
        raise ValueError(f"Missing ETF history {missing}; run ql-research-data industries and ql-fetch --etf-only.")
    index = series[ETF_SAFE_ASSET].index.normalize()
    frames = []
    for field in ("open", "close"):
        frame = pd.DataFrame({symbol: data[field].set_axis(data.index.normalize()) for symbol, data in series.items()})
        frames.append(frame.reindex(index).where(frame.reindex(index) > 0))
    return frames[0], frames[1]


def features_at_close(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close = close.drop(columns=ETF_SAFE_ASSET)
    return {
        "momentum_20": close.pct_change(20, fill_method=None),
        "momentum_60": close.pct_change(60, fill_method=None),
        "trend_distance_60": close / close.rolling(60).mean() - 1,
        "low_volatility_20": -close.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252),
        "reversal_5": -close.pct_change(5, fill_method=None),
    }


def make_panel(raw: dict[str, pd.DataFrame], opening: pd.DataFrame) -> pd.DataFrame:
    tradable = np.logical_and.reduce([frame.notna().to_numpy() for frame in raw.values()])
    ranks = {name: frame.where(tradable).rank(axis=1, pct=True) for name, frame in raw.items()}
    panel = pd.concat({name: frame.stack() for name, frame in ranks.items()}, axis=1).dropna()
    panel.index.names = ["date", "symbol"]
    labels = (opening.shift(-HORIZON - 1) / opening.shift(-1) - 1).stack()
    panel["target"] = labels.reindex(panel.index)
    expiry = opening.index.to_series().shift(-HORIZON - 1)
    panel["label_exit"] = expiry.reindex(panel.index.get_level_values("date")).to_numpy()
    return panel.sort_index()


def factor_diagnostics(raw, panel, days, split, folder) -> None:
    rows, layers = [], []
    prior: dict[tuple[str, int], set[str]] = {}
    pooled = panel["target"].unstack()
    dates = days[::HORIZON]
    for date in dates:
        for name, factor in raw.items():
            factor_row = factor.loc[date].dropna()
            if len(factor_row) < 10 or date not in pooled.index:
                continue
            values = factor_row.sort_values(kind="stable")
            valid = pd.concat([values.rename("factor"), pooled.loc[date].rename("forward")], axis=1)
            valid = valid.reindex(values.index).sort_values("factor", kind="stable")
            if valid["forward"].notna().sum() == 0:
                continue
            if date < split and days.get_loc(date) + HORIZON + 1 >= days.searchsorted(split):
                continue  # Keep IS diagnostic labels fully inside IS.
            complete = valid.dropna()
            segment = "IS" if date < split else "OOS"
            rows.append({
                "date": date, "segment": segment, "factor": name, "n": len(complete),
                "ic": complete["factor"].corr(complete["forward"]) if len(complete) >= 10 else np.nan,
                "rank_ic": complete["factor"].corr(complete["forward"], method="spearman") if len(complete) >= 10 else np.nan,
            })
            for layer, indices in enumerate(np.array_split(np.arange(len(valid)), 5), 1):
                group = valid.iloc[indices]
                members = set(group.index)
                old = prior.get((name, layer), set())
                buys = sum(max(1 / len(members) - (1 / len(old) if symbol in old else 0), 0) for symbol in members)
                sells = sum(max(1 / len(old) - (1 / len(members) if symbol in members else 0), 0) for symbol in old)
                prior[name, layer] = members
                # Missing execution/exit prices make the cohort's return unavailable.
                gross = group["forward"].mean(skipna=False)
                layers.append({
                    "date": date, "segment": segment, "factor": name, "quintile": layer,
                    "gross_forward_return": gross, "net_forward_return": gross - SIDE_COST * (buys + sells),
                    "turnover_one_way": (buys + sells) / 2, "n": len(members),
                })
    ic, quintiles = pd.DataFrame(rows), pd.DataFrame(layers)
    ic.to_csv(folder / "factor_ic.csv", index=False)
    ic.groupby(["segment", "factor"]).agg(
        ic=("ic", "mean"), rank_ic=("rank_ic", "mean"),
        icir=("ic", lambda s: s.mean() / s.std() if s.std() > 0 else np.nan),
        rank_icir=("rank_ic", lambda s: s.mean() / s.std() if s.std() > 0 else np.nan),
        observations=("rank_ic", "count"),
    ).to_csv(folder / "factor_summary.csv")
    quintiles.to_csv(folder / "quintile_windows.csv", index=False)
    quintiles.groupby(["segment", "factor", "quintile"]).agg(
        mean_net_return=("net_forward_return", "mean"), mean_turnover=("turnover_one_way", "mean"),
        observations=("net_forward_return", "count"),
    ).to_csv(folder / "quintile_summary.csv")


def rolling_predictions(panel: pd.DataFrame, dates: pd.DatetimeIndex, variants=None):
    if variants is None:
        variants = {"linear": tuple(FEATURES), "lightgbm": tuple(FEATURES)}
        variants.update({f"lgbm_without_{factor}": tuple(f for f in FEATURES if f != factor) for factor in FEATURES})
    prediction_frames = []
    training_log = []
    panel_date = panel.index.get_level_values("date")
    for i in range(TRAIN_DAYS, len(dates), REFIT_DAYS):
        first_prediction = dates[i]
        test_dates = dates[i:i + REFIT_DAYS]
        train = panel.loc[(panel_date >= dates[i - TRAIN_DAYS]) & (panel_date < first_prediction)
                          & (panel["label_exit"] < first_prediction)].dropna(subset=["target"])
        test = panel.loc[panel_date.isin(test_dates), list(FEATURES)]
        if len(train) < 500 or test.empty:
            continue
        training_log.append({
            "prediction_start": first_prediction, "prediction_end": test_dates[-1],
            "train_start": train.index.get_level_values("date").min(),
            "max_label_exit": train["label_exit"].max(), "training_rows": len(train),
        })
        output = pd.DataFrame(index=test.index)
        for name, features in variants.items():
            columns = list(features)
            x = train[columns]
            if name == "linear":
                design = np.column_stack([np.ones(len(x)), x])
                coef = np.linalg.lstsq(design, train["target"], rcond=None)[0]
                output[name] = test[columns].to_numpy() @ coef[1:] + coef[0]
            else:
                model = lgb.train(
                    {
                        "objective": "regression", "num_leaves": 7, "max_depth": 3, "learning_rate": 0.03,
                        "min_data_in_leaf": 100, "lambda_l2": 1, "seed": 42, "num_threads": 2,
                        "verbosity": -1, "deterministic": True, "force_col_wise": True,
                    },
                    lgb.Dataset(x, label=train["target"]), num_boost_round=80,
                )
                output[name] = model.predict(test[columns], num_threads=2)
        prediction_frames.append(output)
    if not prediction_frames:
        raise ValueError("No eligible rolling model windows")
    return pd.concat(prediction_frames), pd.DataFrame(training_log)


def rotation(scores, gate, vol, opening, closing, first_signal, *, market_risk_on=None) -> tuple[BacktestResult, pd.DataFrame]:
    symbols = opening.columns
    safe = symbols.get_loc(ETF_SAFE_ASSET)
    cash = 1.0
    shares = np.zeros(len(symbols))
    cost_basis = np.zeros(len(symbols))
    marks = np.zeros(len(symbols))
    fills, equity, turnover, closed_pnl = [], [], [], []
    start = opening.index.get_loc(first_signal)
    equity.append((first_signal, cash))
    for i in range(start + 1, len(opening)):
        date = opening.index[i]
        px = opening.iloc[i].to_numpy()
        executable = np.isfinite(px) & (px > 0)
        open_marks = np.where(executable, px, marks)
        signal = opening.index[i - 1]
        risk_off = market_risk_on is not None and not market_risk_on.at[signal]
        risk_invested = np.count_nonzero(shares > 1e-12) - int(shares[safe] > 1e-12) > 0
        if (i - start - 1) % REBALANCE_DAYS == 0 or (risk_off and risk_invested):
            ranked = scores.loc[signal].dropna()
            ranked = ranked[gate.loc[signal].reindex(ranked.index, fill_value=False)]
            chosen = ranked.sort_values(ascending=False, kind="stable").head(TOP_K).index
            target = np.zeros(len(symbols))
            if len(chosen) and not risk_off:
                weights = 1 / vol.loc[signal, chosen]
                target[symbols.get_indexer(chosen)] = (weights / weights.sum()) * (len(chosen) / TOP_K)
            target[safe] = 1 - target.sum()
            capital = cash + shares @ open_marks
            target_value = capital * 0.96 * target
            delta_value = np.where(executable, target_value - shares * open_marks, 0)
            sells = np.minimum(-delta_value.clip(max=0), shares * open_marks)
            cash += sells.sum() * (1 - SIDE_COST)
            buys = delta_value.clip(min=0)
            if buys.sum():
                buys *= min(1.0, cash / (buys.sum() * (1 + SIDE_COST)))
            cash -= buys.sum() * (1 + SIDE_COST)
            for j in np.flatnonzero((buys + sells) > 1e-10):
                if sells[j] > 0:
                    basis_sold = min(sells[j] / (px[j] * shares[j]), 1.0) * cost_basis[j]
                    closed_pnl.append((date, sells[j] * (1 - SIDE_COST) - basis_sold))
                    cost_basis[j] -= basis_sold
                cost_basis[j] += buys[j] * (1 + SIDE_COST)
                shares[j] += (buys[j] - sells[j]) / px[j]
                fills.append(date)
            turnover.append((date, (buys.sum() + sells.sum()) / (2 * capital)))
        px_close = closing.iloc[i].to_numpy()
        marks = np.where(np.isfinite(px_close), px_close, open_marks)
        equity.append((date, cash + shares @ marks))
    pnl = pd.Series([amount for _, amount in closed_pnl],
                    index=pd.DatetimeIndex([date for date, _ in closed_pnl], tz="UTC"), dtype=float)
    result = BacktestResult(pd.Series(dict(equity), name="equity"), pd.DatetimeIndex(fills, tz="UTC"), pnl)
    return result, pd.DataFrame(turnover, columns=["date", "turnover_one_way"])


def main() -> None:
    folder = REPORTS_DIR / "factors"
    folder.mkdir(parents=True, exist_ok=True)
    opening, closing = load_panel()
    raw = features_at_close(closing)
    panel = make_panel(raw, opening)
    factor_diagnostics(raw, panel, opening.index, utc_day(ETF_OOS_SPLIT), folder)
    forecasts, training_log = rolling_predictions(panel, opening.index)
    training_log.to_csv(folder / "training_windows.csv", index=False)
    first_signal = forecasts.index.get_level_values("date").min()
    vol = (-raw["low_volatility_20"]).clip(lower=0.05)
    rule = (raw["momentum_20"] + raw["momentum_60"]) / (2 * vol)
    gate = (rule > 0) & (raw["trend_distance_60"] > 0)
    scores = {"dual_momentum_same_universe": rule, **{
        name: forecasts[name].unstack().reindex(opening.index) for name in forecasts
    }}
    results = {}
    for name, score in scores.items():
        results[name], turnover = rotation(score, gate, vol, opening, closing, first_signal)
        turnover.to_csv(folder / f"{name}_turnover.csv", index=False)
    common = {"legacy_etf_rotation": load_baseline_result("etf"), **results}
    metrics = comparison(common, ETF_OOS_SPLIT, 252)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    pd.DataFrame({name: result.daily for name, result in common.items()}).to_csv(folder / "daily_equity.csv", index_label="date")
    print(metrics.loc[metrics["segment"].eq("OOS"), ["strategy", "net_return_pct", "sharpe_daily", "fills"]].to_string(index=False))


if __name__ == "__main__":
    main()
