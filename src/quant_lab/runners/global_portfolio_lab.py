"""Global ETF rotation, three-coin capital blend and causal two-leg risk audit."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib import pyplot as plt
from nautilus_trader.model.enums import BarAggregation

from quant_lab.carver_execution import FuturesTape, simulate_carver
from quant_lab.comparison import BacktestResult, comparison, performance, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_UNIVERSE, ETF_OOS_SPLIT, ETF_UNIVERSE, REPORTS_DIR
from quant_lab.data.global_etf import GLOBAL_ETFS, load_global_frames
from quant_lab.instruments import df_to_nautilus_bars, make_bar_type, make_cn_etf_instrument
from quant_lab.risk.portfolio_risk import HARD_DD, RiskLimits, simulate_risk
from quant_lab.runners.audit_baselines import BaselineMarket, load_baseline_result
from quant_lab.runners.futures_carver_lab import BASE, binary_replay, forecasts, load_market
from quant_lab.runners.portfolio_lab import ALLOC_COST, allocate, fx_in_usd

OUTPUT = REPORTS_DIR / "portfolio_upgrade"
WINDOWS = ("2024-09", "2025-10")
NO_LIMITS = RiskLimits(False, False, False)
PAIRS = {
    "original": ("binary_3", "etf_6"),
    "etf_only_upgrade": ("binary_3", "etf_10_bucket"),
    "crypto_only_upgrade": ("ensemble_3", "etf_6"),
    "upgraded": ("ensemble_3", "etf_10_bucket"),
}
SHARPE_TOLERANCE = .20


def etf_replay(frames, assets, *, grouped):
    instruments, bars, types = [], [], []
    counts = Counter()
    for asset in assets:
        instrument = make_cn_etf_instrument(asset)
        bar_type = make_bar_type(instrument.id, 1, BarAggregation.DAY)
        frame = frames[asset.code]
        counts.update(frame.index.as_unit("ns").asi8.tolist())
        instruments.append(instrument)
        types.append(str(bar_type))
        bars.append(df_to_nautilus_bars(frame, bar_type, instrument))
    market = BaselineMarket("etf", instruments, bars, tuple(types))
    log = []
    result = market.run(
        session_counts=tuple((stamp, n) for stamp, n in counts.items() if n != len(assets)),
        asset_buckets=tuple(asset.category for asset in assets) if grouped else (),
        rebalance_log=log,
    )
    weights = pd.DataFrame([row["weights"] for row in log], index=[row["date"] for row in log]).fillna(0.)
    return result, weights


def study_etfs(folder):
    frozen = load_baseline_result("etf")
    frames, coverage = load_global_frames(frozen.daily.index)
    coverage.to_csv(folder / "etf_coverage.csv", index=False, encoding="utf-8-sig")
    prices = pd.DataFrame({symbol: frame["close"] for symbol, frame in frames.items()})
    returns = prices.pct_change(fill_method=None)
    returns.loc[returns.index < utc_day(ETF_OOS_SPLIT)].corr().to_csv(folder / "etf_correlation_is.csv")
    returns.loc[returns.index >= utc_day(ETF_OOS_SPLIT)].corr().to_csv(folder / "etf_correlation_oos.csv")
    results = {}
    for name, assets, grouped in (("etf_6", ETF_UNIVERSE, False), ("etf_10_flat", GLOBAL_ETFS, False),
                                  ("etf_10_bucket", GLOBAL_ETFS, True)):
        run, weights = etf_replay(frames, assets, grouped=grouped)
        if not run.daily.index.equals(frozen.daily.index):
            raise ValueError(f"{name}: session clock differs from the original six ETFs")
        if name == "etf_6":
            np.testing.assert_allclose(run.daily, frozen.daily, rtol=1e-10, atol=.01)
            if not run.fills.equals(frozen.fills):
                raise ValueError("Six-ETF replay differs from the frozen fills")
        if grouped:
            for bucket in ("equity", "overseas", "commodity"):
                symbols = [a.code for a in assets if a.category == bucket]
                if weights.reindex(columns=symbols).gt(0).sum(axis=1).gt(1).any():
                    raise ValueError("Multiple assets in a risk bucket")
        weights.to_csv(folder / f"{name}_targets.csv", index_label="signal_date")
        results[name] = run
    comparison(results, ETF_OOS_SPLIT, 252).to_csv(folder / "etf_baseline_vs_new.csv", index=False)
    pd.DataFrame({s: r.daily for s, r in results.items()}).to_csv(folder / "etf_nav_cny.csv", index_label="date")
    return results


def capital_blend(daily):
    """Two independent units of net NAV. Charge drift transfers once per month."""
    daily = daily[["binary_3", "carver_3"]]
    if not daily.index.equals(pd.date_range(daily.index[0], periods=len(daily), freq="D")) or not (
        np.isfinite(daily.to_numpy()).all() and daily.gt(0).all().all()
    ):
        raise ValueError("Blend requires complete positive daily NAVs")
    returns = daily.pct_change(fill_method=None)
    values = np.full(2, .5)
    path = [1.]
    records = []
    for i, date in enumerate(returns.index[1:], 1):
        before = values.sum()
        turnover = 0.
        if date.month != returns.index[i - 1].month:
            turnover = np.abs(values / before - .5).sum()
            values[:] = .5 * before * (1 - turnover * ALLOC_COST)
        records.append((date, values[0] / before, values[1] / before, turnover))
        values *= 1 + returns.iloc[i].to_numpy()
        path.append(values.sum())
    weights = pd.DataFrame(records, columns=["date", "binary_3", "carver_3", "transfer_turnover"]).set_index("date")
    return pd.Series(path, index=daily.index), weights


def study_crypto(folder):
    data = load_market(CRYPTO_UNIVERSE)
    forecast, vol, _ = forecasts(data, CRYPTO_UNIVERSE, BASE)
    tape = FuturesTape.build(CRYPTO_UNIVERSE, data)
    sleeves = {"binary_3": binary_replay(data, CRYPTO_UNIVERSE),
               "carver_3": simulate_carver(tape, forecast.to_numpy(), vol.to_numpy(), BASE)}
    results = {s: sim.result for s, sim in sleeves.items()}
    daily = pd.DataFrame({s: r.daily for s, r in results.items()})
    frozen = pd.read_csv(REPORTS_DIR / "futures_carver" / "daily_equity.csv")
    frozen.index = pd.to_datetime(frozen["date"], utc=True)
    if not daily.index.equals(frozen.index):
        raise ValueError("Crypto calendar changed")
    np.testing.assert_allclose(daily, frozen[daily.columns], rtol=1e-10)
    nav, weights = capital_blend(daily)
    fills = results["binary_3"].fills.append(results["carver_3"].fills).sort_values()
    results["ensemble_3"] = BacktestResult(nav * daily.iloc[0, 0], fills)
    ledger = {}
    for name, run in sleeves.items():
        traded = run.events.groupby(run.events["timestamp"].dt.normalize())["notional_usdt"].sum()
        ledger[name] = traded.reindex(daily.index, fill_value=0) / daily[name].shift()
    turnover = pd.DataFrame(ledger).iloc[1:]
    turnover["ensemble_3"] = (turnover * weights[daily.columns]).sum(axis=1) + weights["transfer_turnover"]
    metrics = comparison(results, CRYPTO_OOS_SPLIT, 365)
    for row in metrics.itertuples():
        window = turnover.loc[str(row.start):str(row.end), row.strategy]
        metrics.loc[row.Index, "annual_gross_turnover_pct"] = window.mean() * 36500
        names = list(sleeves) if row.strategy == "ensemble_3" else [row.strategy]
        count = 0
        for name in names:
            events = sleeves[name].events
            mask = events["timestamp"].dt.date.between(row.start, row.end)
            count += int(events.loc[mask, "event"].eq("liquidation").sum())
        metrics.loc[row.Index, "liquidations"] = count
    metrics.to_csv(folder / "crypto_baseline_vs_new.csv", index=False)
    weights.to_csv(folder / "ensemble_allocations.csv")
    daily["ensemble_3"] = results["ensemble_3"].daily
    daily.to_csv(folder / "crypto_nav_usdt.csv", index_label="date")
    return daily, weights, sleeves


def pair_name(case):
    return case.removesuffix("_vol_dd").removesuffix("_vol").removesuffix("_guarded").removesuffix("_calendar")


def intraday_marks(crypto, weights, sleeves, converted, runs, traces):
    """Audit 4h closes only. The overlay never trades on these intermediate marks."""
    marks = pd.DataFrame({name: sim.result.equity for name, sim in sleeves.items()})
    marks = marks.loc[marks.index.normalize().isin(runs["original"].returns.index)]
    dates = marks.index.normalize()
    if not marks.index.equals(pd.date_range(dates[0], dates[-1] + pd.Timedelta(hours=20), freq="4h")):
        raise ValueError("Incomplete four-hour audit path")
    relative = marks / crypto[marks.columns].shift().reindex(dates).to_numpy()
    fractions = weights[marks.columns].reindex(dates).to_numpy()
    relative["ensemble_3"] = (relative * fractions).sum(axis=1)
    funds = pd.DataFrame(converted).pct_change(fill_method=None).reindex(dates)
    # China close at 07:00 UTC. Reflect the daily USD mark at the next 4h observation.
    funds.index = marks.index
    funds.loc[marks.index.hour < 8] = 0.
    paths = {}
    for name, trace in traces.items():
        coin, fund = PAIRS[pair_name(name)]
        daily = runs[name].daily
        budget = (daily.shift().loc[trace.index] - trace.cost).reindex(dates).to_numpy()
        split = trace.reindex(dates).set_axis(marks.index)
        path = budget * (split.cash + split.crypto * relative[coin] + split.etf * (1 + funds[fund]))
        np.testing.assert_allclose(path.resample("1D").last(), daily.iloc[1:], rtol=1e-10)
        paths[name] = path
    return pd.DataFrame(paths)


def stress_windows(runs, traces, marks):
    rows = []
    for name, run in runs.items():
        equity = run.daily
        global_dd = equity / equity.cummax() - 1
        for month in WINDOWS:
            sample = run.returns.loc[month]
            trace = traces.get(name)
            pressure = global_dd.loc[month]
            summary = performance(sample, 365)
            row = dict(strategy=name, month=month, net_return_pct=summary["net_return_pct"],
                       month_peak_drawdown_pct=summary["max_drawdown_pct"],
                       running_peak_drawdown_pct=pressure.min() * 100, worst_day_pct=sample.min() * 100,
                       worst_drawdown_date=pressure.idxmin().date(),
                       red_line_days=int(pressure.le(-HARD_DD).sum()))
            if trace is not None:
                window = trace.loc[month]
                path = marks[name]
                high_water = (path / path.cummax().clip(lower=1) - 1).loc[month]
                local = path.loc[month]
                initial = path.loc[path.index < local.index[0]].iloc[-1]
                local_dd = local / local.cummax().clip(lower=initial) - 1
                row.update(min_scale=window.scale.min(), peak_correlation=window.correlation_30d.max(),
                           max_vol_pct=window.vol_20d.max() * 100, manual_alerts=int(window.alert.sum()),
                           month_drawdown_4h_pct=local_dd.min() * 100,
                           running_drawdown_4h_pct=high_water.min() * 100,
                           worst_4h_utc=high_water.idxmin(), red_line_4h_marks=int(high_water.le(-HARD_DD).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def risk_assessment(metrics, traces, marks):
    rows = []
    scores = metrics.set_index(["strategy", "segment"]).sharpe_daily
    for name, trace in traces.items():
        base = pair_name(name) + "_calendar"
        dd4 = marks[name] / marks[name].cummax().clip(lower=1) - 1
        realized = trace.nav / trace.nav.shift().fillna(1.) - 1
        for row in metrics.loc[metrics.strategy.eq(name)].itertuples():
            part = trace.loc[str(row.start):str(row.end)]
            observations = dd4.loc[str(row.start):str(row.end)]
            loss = scores.at[(base, row.segment)] - row.sharpe_daily
            breached = part[part.drawdown.le(-HARD_DD)]
            rows.append(dict(strategy=name, segment=row.segment, comparator=base,
                             sharpe_loss=loss, sharpe_pass=loss <= SHARPE_TOLERANCE,
                             running_drawdown_pct=part.drawdown.min() * 100,
                             running_drawdown_4h_pct=observations.min() * 100,
                             red_line_days=len(breached), red_line_4h_marks=int(observations.le(-HARD_DD).sum()),
                             first_breach=breached.index[0].date() if len(breached) else None,
                             alerts=int(part.alert.sum()), avg_exposure=part.exposure.mean(),
                             realized_vol_pct=realized.loc[part.index].std() * np.sqrt(365) * 100,
                             constrained_days=int(part.exposure.gt(part.scale + 1e-10).sum()),
                             reduced_days=int(part.scale.lt(1.).sum()),
                             high_correlation_days=int(part.corr_limit.lt(1.).sum()),
                             annual_gross_turnover=part.turnover.mean() * 365,
                             annual_cost_bps=part.turnover.mean() * 365 * ALLOC_COST * 1e4,
                             passed=loss <= SHARPE_TOLERANCE and breached.empty and observations.min() > -HARD_DD))
    return pd.DataFrame(rows)


def paired_sharpe_intervals(daily, *, block=30, draws=2000, seed=2024):
    """Descriptive OOS uncertainty. Reuse the same calendar blocks for both paths."""
    rng = np.random.default_rng(seed)
    oos = daily.pct_change(fill_method=None).loc[utc_day(CRYPTO_OOS_SPLIT):]
    n = len(oos)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block))
    days = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    samples, points = {}, {}
    for name, series in oos.items():
        values = series.to_numpy()[days]
        samples[name] = np.sqrt(365) * values.mean(axis=1) / values.std(axis=1, ddof=1)
        points[name] = np.sqrt(365) * series.mean() / series.std(ddof=1)
    rows = []
    for candidate, base in [
        ("crypto_only_upgrade", "original"), ("etf_only_upgrade", "original"), ("upgraded", "original"),
        ("crypto_only_upgrade_calendar", "original_calendar"),
        *((f"{key}_guarded", f"{key}_calendar") for key in PAIRS),
    ]:
        change = samples[candidate] - samples[base]
        lo, hi = np.quantile(change, [.025, .975])
        rows.append(dict(candidate=candidate, baseline=base, oos_days=n, block_days=block,
                         repetitions=draws, seed=seed, sharpe_delta=points[candidate] - points[base],
                         p025=lo, p975=hi))
    return pd.DataFrame(rows)


def study_portfolios(folder, crypto, etfs, weights, sleeves):
    sessions = etfs["etf_6"].daily.index
    converted = {name: fx_in_usd(run.daily, crypto.index) for name, run in etfs.items()}
    pairs = {}
    runs, traces, alerts = {}, {}, []
    for name, (coin, fund) in PAIRS.items():
        pair = pd.DataFrame({"crypto": crypto[coin], "etf": converted[fund]})
        pairs[name] = pair
        runs[name], _ = allocate(pair, "risk_parity")
    reference = pd.read_csv(REPORTS_DIR / "portfolio_two_leg" / "daily_equity_usd.csv")
    reference.index = pd.to_datetime(reference["date"], utc=True)
    if not reference.index.equals(runs["original"].daily.index):
        raise ValueError("Original allocation dates differ from the frozen study")
    np.testing.assert_allclose(runs["original"].daily, reference["risk_parity"], rtol=1e-10)
    cases = [(f"{key}_{suffix}", pair, limits) for key, pair in pairs.items()
             for suffix, limits in (("calendar", NO_LIMITS), ("guarded", RiskLimits()))]
    cases.extend([("upgraded_vol", pairs["upgraded"], RiskLimits(True, False, False)),
                  ("upgraded_vol_dd", pairs["upgraded"], RiskLimits(True, True, False))])
    for name, pair, limits in cases:
        messages = []
        result, trace = simulate_risk(pair, etf_sessions=sessions, limits=limits, on_alert=messages.append)
        runs[name], traces[name] = result, trace
        if not (trace["last_input_date"] < trace.index).all() or trace.exposure.gt(1 + 1e-10).any():
            raise ValueError("Invalid allocation date or leverage")
        trace.to_csv(folder / f"{name}_risk.csv")
        for stamp, message in zip(trace.index[trace.alert], messages, strict=True):
            alerts.append(dict(strategy=name, date=stamp.date(), message=message))
            print(f"[历史告警] {name} {message}")
    pd.DataFrame(alerts, columns=["strategy", "date", "message"]).to_csv(
        folder / "manual_alerts.csv", index=False, encoding="utf-8-sig")
    metrics = comparison(runs, CRYPTO_OOS_SPLIT, 365)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    marks = intraday_marks(crypto, weights, sleeves, converted, runs, traces)
    marks.to_csv(folder / "four_hour_nav_usd.csv", index_label="timestamp_utc")
    stress_windows(runs, traces, marks).to_csv(folder / "stress_windows.csv", index=False)
    assessment = risk_assessment(metrics, traces, marks)
    assessment.to_csv(folder / "risk_assessment.csv", index=False)
    print(assessment.loc[assessment.strategy.str.endswith("_guarded"), [
        "strategy", "segment", "sharpe_loss", "red_line_days", "red_line_4h_marks", "passed"
    ]].to_string(index=False))
    legs = pd.concat([crypto, pd.DataFrame(converted)], axis=1)
    legs.to_csv(folder / "leg_nav_usd.csv", index_label="date")
    returns = legs.pct_change(fill_method=None)
    returns.corr().to_csv(folder / "correlation.csv")
    returns.loc[utc_day(CRYPTO_OOS_SPLIT):].corr().to_csv(folder / "correlation_oos.csv")
    daily = pd.DataFrame({name: r.daily for name, r in runs.items()})
    daily.to_csv(folder / "daily_equity_usd.csv", index_label="date")
    paired_sharpe_intervals(daily).to_csv(folder / "oos_sharpe_intervals.csv", index=False)
    return runs, traces


def plot_study(folder, runs, traces):
    """A common date axis, with stress months shaded and the frozen split marked."""
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    labels = {
        "original_calendar": ("原 6 只 + 二元", "6 ETFs + binary", "#67798d"),
        "crypto_only_upgrade_calendar": ("原 6 只 + 集成", "6 ETFs + blend", "#2262b7"),
        "upgraded_calendar": ("分桶 10 只 + 集成", "10 ETFs + blend", "#c27922"),
        "upgraded_guarded": ("分桶 10 只 + 集成 + 风控", "10 ETFs + blend + controls", "#047c6c"),
    }
    def local(cn, en):
        return cn if font else en

    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False,
                         "text.color": "#19374b", "axes.labelcolor": "#19374b", "font.size": 10}):
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [1.5, 1.1, .85]})
        fig.subplots_adjust(top=.86, bottom=.085, left=.09, right=.975, hspace=.16)
        fig.suptitle(local("两腿组合   /   ETF 交易日约束下的净值、回撤与仓位",
                           "Two-sleeve portfolio   /   ETF session constraints"), fontsize=16,
                     x=.09, ha="left", y=.975, weight="bold")
        for name, (cn, en, color) in labels.items():
            path = runs[name].daily
            width = 1.7 if name.endswith("_guarded") else 1.1
            axes[0].plot(path.index, path, label=local(cn, en), lw=width, color=color)
            axes[1].plot(path.index, (path / path.cummax() - 1) * 100, lw=width, color=color)
        axes[0].legend(loc="lower left", bbox_to_anchor=(-.01, 1), ncol=4, frameon=False)
        axes[0].set_ylabel(local("美元净值", "NAV (USD)"))
        axes[1].set_ylabel(local("持续回撤 (%)", "Drawdown (%)"))
        for y, line in [(-8, "#a78258"), (-12, "#b32a39")]:
            axes[1].axhline(y, linestyle="--", lw=1, color=line)
        axes[1].set_yticks([-16, -12, -8, -4, 0])
        trace = traces["upgraded_guarded"]
        axes[2].fill_between(trace.index, 0, trace.exposure * 100, color="#b7dfd7")
        axes[2].plot(trace.index, trace.exposure * 100, color="#047c6c", lw=.85)
        axes[2].set_ylabel(local("风控后仓位 (%)", "Exposure (%)"))
        axes[2].set_yticks([0, 25, 50, 75, 100])
        axes[2].set_ylim(0, 108)
        for ax in axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors="#426173")
            ax.margins(x=0)
            ax.grid(axis="y", lw=.6, color="#cbd7e0", alpha=.7)
            ax.axvline(utc_day(CRYPTO_OOS_SPLIT), lw=1, color="#3c546a", linestyle=":")
            for month in WINDOWS:
                start = utc_day(month + "-01")
                ax.axvspan(start, start + pd.offsets.MonthBegin(), color="#e7ac42", alpha=.17)
        axes[0].text(utc_day(CRYPTO_OOS_SPLIT), .96, "  OOS", va="top", transform=axes[0].get_xaxis_transform())
        axes[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 5, 9]))
        axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.savefig(folder / "portfolio_risk.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=OUTPUT)
    folder = parser.parse_args().report_dir
    folder.mkdir(parents=True, exist_ok=True)
    etfs = study_etfs(folder)
    print("ETF replay checked against frozen six-ETF calendar, equity and fills", flush=True)
    crypto, weights, sleeves = study_crypto(folder)
    runs, traces = study_portfolios(folder, crypto, etfs, weights, sleeves)
    plot_study(folder, runs, traces)
    print(f"Saved {len(runs)} portfolio comparisons in {folder}")


if __name__ == "__main__":
    main()
