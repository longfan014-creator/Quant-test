"""Nautilus parameter sensitivity and rolling holdout audit for the legacy strategies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import CNY, USDT
from nautilus_trader.model.enums import AccountType, BarAggregation, OmsType
from nautilus_trader.model.objects import Money

from quant_lab.comparison import BacktestResult, comparison, daily_sharpe, utc_day
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_TIMEFRAME, CRYPTO_UNIVERSE, ETF_OOS_SPLIT, ETF_SAFE_ASSET, ETF_UNIVERSE, REPORTS_DIR
from quant_lab.data.store import MarketStore
from quant_lab.instruments import BINANCE_VENUE, CN_ETF_VENUE, df_to_nautilus_bars, make_bar_type, make_binance_spot_instrument, make_cn_etf_instrument
from quant_lab.strategies.crypto_cta import CryptoTrendCTAConfig, CryptoTrendCTAStrategy
from quant_lab.strategies.etf_rotation import EtfRotationConfig, MultiAssetEtfRotationStrategy


@dataclass
class BaselineMarket:
    name: str
    instruments: list
    bars: list
    bar_types: tuple[str, ...]

    @classmethod
    def load(cls, name: str, *, etf_commission: str = "0.00015") -> BaselineMarket:
        store = MarketStore()
        try:
            if name == "crypto":
                instruments = [make_binance_spot_instrument(asset) for asset in CRYPTO_UNIVERSE]
                frames = [store.load_crypto(asset.nautilus_symbol, CRYPTO_TIMEFRAME) for asset in CRYPTO_UNIVERSE]
                step, aggregation = 4, BarAggregation.HOUR
            elif name == "etf":
                instruments = [make_cn_etf_instrument(asset, commission_rate=etf_commission) for asset in ETF_UNIVERSE]
                frames = [store.load_etf(asset.code) for asset in ETF_UNIVERSE]
                if all(not frame.empty for frame in frames):
                    common = frames[0].index.intersection(frames[1].index)
                    for frame in frames[2:]:
                        common = common.intersection(frame.index)
                    frames = [frame.loc[common] for frame in frames]
                step, aggregation = 1, BarAggregation.DAY
            else:
                raise ValueError(f"Unknown baseline {name}")
        finally:
            store.close()
        if any(frame.empty for frame in frames):
            raise ValueError(f"Missing {name} history. Run ql-fetch.")
        bar_types = [make_bar_type(inst.id, step=step, aggregation=aggregation) for inst in instruments]
        bars = [df_to_nautilus_bars(frame, bt, inst) for frame, bt, inst in zip(frames, bar_types, instruments)]
        return cls(name, instruments, bars, tuple(map(str, bar_types)))

    def run(self, paper_replay=None, *, slippage_probability=1.0, rebalance_log=None, **parameters) -> BacktestResult:
        crypto = self.name == "crypto"
        venue = BINANCE_VENUE if crypto else CN_ETF_VENUE
        engine = BacktestEngine(config=BacktestEngineConfig(
            trader_id="QL-CRYPTO-BT-001" if crypto else "QL-ETF-BT-001",
            logging=LoggingConfig(log_level="ERROR"),
        ))
        try:
            engine.add_venue(
                venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.CASH,
                starting_balances=[Money(100_000, USDT) if crypto else Money(500_000, CNY)],
                fee_model=MakerTakerFeeModel(),
                fill_model=FillModel(prob_fill_on_limit=0.5, prob_slippage=slippage_probability, random_seed=42),
                bar_execution=True,
            )
            for inst, bars in zip(self.instruments, self.bars):
                engine.add_instrument(inst)
                engine.add_data(bars)
            if paper_replay is not None:
                strategy = paper_replay(CryptoTrendCTAConfig(bar_types=self.bar_types, **parameters))
            elif crypto:
                strategy = CryptoTrendCTAStrategy(CryptoTrendCTAConfig(bar_types=self.bar_types, **parameters))
            else:
                strategy = MultiAssetEtfRotationStrategy(EtfRotationConfig(
                    bar_types=self.bar_types, safe_instrument_id=f"{ETF_SAFE_ASSET}.{venue}", **parameters,
                ))
            engine.add_strategy(strategy)
            engine.run()
            if paper_replay is not None:
                return strategy.replay_result()
            if rebalance_log is not None:
                rebalance_log.extend(strategy.rebalance_log)
            fills = engine.trader.generate_fills_report()
            times = pd.DatetimeIndex(pd.to_datetime(fills.get("ts_event", []), utc=True))
            positions = engine.trader.generate_positions_report()
            pnl = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="closed_pnl")
            if not positions.empty:
                closed = positions.loc[positions["ts_closed"].notna() & positions["realized_pnl"].notna()]
                pnl = closed["realized_pnl"].astype(str).str.split().str[0].astype(float)
                pnl.index = pd.DatetimeIndex(pd.to_datetime(closed["ts_closed"], utc=True))
            return BacktestResult(strategy.get_equity_series(), times, pnl)
        finally:
            engine.dispose()


def run_audit(name: str) -> None:
    market = BaselineMarket.load(name)
    if name == "crypto":
        axes = ("entry_lookback", "stop_atr_mult")
        values = ([28, 35, 42, 49, 56], [2, 2.5, 3, 3.5, 4])
        baseline, split, periods = (42, 3), CRYPTO_OOS_SPLIT, 365
        train_months, hold_months = 12, 3
    else:
        axes = ("mom_long", "trend_ma")
        values = ([40, 50, 60, 70, 80], [40, 50, 60, 70, 80])
        baseline, split, periods = (60, 60), ETF_OOS_SPLIT, 252
        train_months, hold_months = 24, 6
    folder = REPORTS_DIR / "robustness" / name
    folder.mkdir(parents=True, exist_ok=True)
    results = {pair: market.run(**dict(zip(axes, pair))) for pair in product(*values)}
    returns = pd.DataFrame({key: result.returns for key, result in results.items()}).dropna()
    cutoff = utc_day(split)
    surfaces = {
        "IS": returns.loc[returns.index < cutoff].apply(daily_sharpe, periods=periods),
        "OOS": returns.loc[returns.index >= cutoff].apply(daily_sharpe, periods=periods),
    }
    surface = pd.DataFrame(surfaces).rename_axis(axes)
    surface.to_csv(folder / "sensitivity.csv")
    _plot_surface(surface, axes, baseline, folder / "sensitivity.png")

    folds = []
    boundary = cutoff
    while boundary + pd.DateOffset(months=hold_months) <= returns.index[-1] + pd.Timedelta(days=1):
        train_start = boundary - pd.DateOffset(months=train_months)
        hold_end = boundary + pd.DateOffset(months=hold_months)
        train = returns.loc[(returns.index >= train_start) & (returns.index < boundary)]
        test = returns.loc[(returns.index >= boundary) & (returns.index < hold_end)]
        if train_start < returns.index[0] or len(test) < 20:
            boundary = hold_end
            continue
        scores = train.apply(daily_sharpe, periods=periods)
        best = scores.idxmax() if scores.notna().any() else baseline
        folds.append({
            "train_start": train.index[0].date(), "train_end": train.index[-1].date(),
            "oos_start": test.index[0].date(), "oos_end": test.index[-1].date(),
            **dict(zip(axes, best)),
            "train_selected_sharpe": scores[best],
            "oos_selected_sharpe": daily_sharpe(test[best], periods),
            "oos_baseline_sharpe": daily_sharpe(test[baseline], periods),
            "oos_grid_median_sharpe": test.apply(daily_sharpe, periods=periods).median(),
        })
        boundary = hold_end
    if not folds:
        raise ValueError(f"No complete Walk-Forward folds for {name}")
    folds = pd.DataFrame(folds)
    folds.to_csv(folder / "walk_forward.csv", index=False)
    distribution = folds.filter(like="oos_").select_dtypes("number")
    distribution.describe().to_csv(folder / "walk_forward_distribution.csv")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.axhline(0, color="grey", linewidth=1)
    for col, label in (("oos_baseline_sharpe", "Frozen baseline"), ("oos_selected_sharpe", "IS-selected")):
        ax.plot(folds["oos_start"].astype(str), folds[col], marker="o", label=label)
    ax.set(title=f"{name.upper()} Walk-Forward OOS", ylabel="Annualized daily Sharpe", xlabel="OOS start")
    ax.legend()
    fig.savefig(folder / "walk_forward.png", dpi=150)
    plt.close(fig)
    # Keep the default intact. The sole fixed challenger is selected before the fixed OOS split.
    challenger = surface["IS"].idxmax()
    comparison({"legacy_frozen": results[baseline], "fixed_IS_selected": results[challenger]}, split, periods).to_csv(
        folder / "baseline_vs_new.csv", index=False,
    )
    results[baseline].daily.rename("equity").to_csv(folder / "baseline_daily.csv", index_label="date")
    results[baseline].fills.to_series(index=range(len(results[baseline].fills)), name="timestamp").to_csv(
        folder / "baseline_fills.csv", index=False,
    )
    results[baseline].closed_pnl.rename("closed_pnl").to_csv(folder / "baseline_closed_trades.csv", index_label="timestamp")
    print(f"{name}: 25 parameter runs, {len(folds)} complete folds; fixed IS challenger {challenger}")


def _plot_surface(surface, axes, baseline, output) -> None:
    vmax = max(1.0, float(np.nanmax(np.abs(surface.to_numpy()))))
    fig, panels = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharey=True)
    for ax, field in zip(panels, ("IS", "OOS")):
        grid = surface[field].unstack()
        im = ax.imshow(grid, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set(xticks=range(len(grid.columns)), xticklabels=grid.columns, xlabel=axes[1],
               yticks=range(len(grid.index)), yticklabels=grid.index, ylabel=axes[0], title=f"{field} daily Sharpe")
        for i, j in product(range(len(grid.index)), range(len(grid.columns))):
            value = grid.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.65 * vmax else "black")
        ax.scatter(grid.columns.get_loc(baseline[1]), grid.index.get_loc(baseline[0]),
                   marker="s", s=900, facecolors="none", edgecolors="#e8a000", linewidths=2)
    fig.colorbar(im, ax=panels, shrink=.75)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def load_baseline_result(name: str) -> BacktestResult:
    folder = REPORTS_DIR / "robustness" / name
    daily = pd.read_csv(folder / "baseline_daily.csv")
    equity = daily.set_index(pd.to_datetime(daily["date"], utc=True))["equity"]
    fills = pd.read_csv(folder / "baseline_fills.csv")
    closed = pd.read_csv(folder / "baseline_closed_trades.csv")
    pnl = closed.set_index(pd.to_datetime(closed["timestamp"], utc=True))["closed_pnl"]
    return BacktestResult(equity, pd.DatetimeIndex(pd.to_datetime(fills["timestamp"], utc=True)), pnl)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", nargs="?", default="all", choices=("all", "crypto", "etf"))
    args = parser.parse_args()
    for market in ("crypto", "etf") if args.market == "all" else (args.market,):
        run_audit(market)


if __name__ == "__main__":
    main()
