"""CLI runner: A-Share & Cross-Border Multi-Asset ETF Rotation backtest in NautilusTrader."""

from __future__ import annotations

import argparse

import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import AccountType, BarAggregation, OmsType
from nautilus_trader.model.objects import Money
from rich.console import Console
from rich.table import Table

from quant_lab.analytics import save_tearsheet, summarize_trades
from quant_lab.config import (
    ETF_OOS_SPLIT,
    ETF_SAFE_ASSET,
    ETF_UNIVERSE,
    REPORTS_DIR,
    ensure_dirs,
)
from quant_lab.data.store import MarketStore
from quant_lab.instruments import (
    CN_ETF_VENUE,
    df_to_nautilus_bars,
    make_bar_type,
    make_cn_etf_instrument,
)
from quant_lab.strategies.etf_rotation import EtfRotationConfig, MultiAssetEtfRotationStrategy


def run_etf_backtest(initial_cny: float = 500_000.0) -> None:
    ensure_dirs()
    console = Console()
    store = MarketStore()

    try:
        # Load all ETFs (hfq) and align strictly to common trading days so multi-bar dispatch is synchronized
        raw_dfs: dict[str, pd.DataFrame] = {}
        common_index: pd.DatetimeIndex | None = None
        for asset in ETF_UNIVERSE:
            df = store.load_etf(asset.code, adjust="hfq")
            if df.empty:
                raise RuntimeError(f"No hfq ETF data for {asset.code}. Run `uv run ql-fetch --etf-only` first.")
            raw_dfs[asset.code] = df
            common_index = df.index if common_index is None else common_index.intersection(df.index)

        assert common_index is not None and len(common_index) > 100
        common_index = common_index.sort_values()

        engine = BacktestEngine(
            config=BacktestEngineConfig(
                trader_id="QL-ETF-BT-001",
                logging=LoggingConfig(log_level="ERROR"),
            )
        )
        engine.add_venue(
            venue=CN_ETF_VENUE,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(initial_cny, CNY)],
            fee_model=MakerTakerFeeModel(),
            fill_model=FillModel(
                prob_fill_on_limit=0.5,
                prob_slippage=1.0,
                random_seed=42,
            ),
            bar_execution=True,
        )

        bar_type_strs: list[str] = []
        safe_id_str = ""
        csi300_close: pd.Series | None = None

        for asset in ETF_UNIVERSE:
            aligned = raw_dfs[asset.code].loc[common_index]
            inst = make_cn_etf_instrument(asset, commission_rate="0.00015")
            bt = make_bar_type(inst.id, step=1, aggregation=BarAggregation.DAY)
            bars = df_to_nautilus_bars(aligned, bt, inst)

            engine.add_instrument(inst)
            engine.add_data(bars)
            bar_type_strs.append(str(bt))

            if asset.code == ETF_SAFE_ASSET:
                safe_id_str = str(inst.id)
            if asset.code == "510300":
                csi300_close = aligned["close"].copy()

        strategy = MultiAssetEtfRotationStrategy(
            config=EtfRotationConfig(
                bar_types=tuple(bar_type_strs),
                safe_instrument_id=safe_id_str,
                venue_name="CN_ETF",
            )
        )
        engine.add_strategy(strategy)

        console.print(
            "[bold cyan]Running NautilusTrader A-Share & Cross-Border ETF Rotation Backtest "
            "(6 ETFs hfq, 100-share lots, 1.5 bps fee + slippage)...[/bold cyan]"
        )
        engine.run()

        strat_eq = strategy.get_equity_series()
        positions_df = engine.trader.generate_positions_report()
        orders_df = engine.trader.generate_order_fills_report()
        trade_stats = summarize_trades(positions_df)
        trade_stats["filled_orders"] = int(len(orders_df)) if orders_df is not None else 0
        trade_stats["rebalances"] = len(strategy.rebalance_log)

        assert csi300_close is not None
        out_png = REPORTS_DIR / "etf_rotation_tearsheet.png"
        out_json = REPORTS_DIR / "etf_rotation_audit.json"

        metrics = save_tearsheet(
            title="A-Share & Cross-Border Multi-Asset ETF Rotation (NautilusTrader | hfq | 100-lot)",
            strategy_equity=strat_eq,
            benchmark_equity=csi300_close,
            benchmark_name="CSI 300 ETF (510300)",
            oos_split=ETF_OOS_SPLIT,
            periods_per_year=252,
            out_png=out_png,
            out_json=out_json,
            extra_summary=trade_stats,
        )

        table = Table(title="A-Share ETF Rotation Audit (Daily Wallet Balance Basis)")
        for col in ("Segment", "Period", "Total %", "CAGR %", "AnnVol %", "Sharpe", "Sortino", "MaxDD %", "Calmar"):
            table.add_column(col)
        for m in metrics.values():
            table.add_row(
                m.label,
                f"{m.start_date} ~ {m.end_date}",
                f"{m.total_return_pct:+.2f}%",
                f"{m.cagr_pct:+.2f}%",
                f"{m.ann_vol_pct:.2f}%",
                f"{m.sharpe_daily:.2f}",
                f"{m.sortino_daily:.2f}",
                f"{m.max_drawdown_pct:.2f}%",
                f"{m.calmar:.2f}",
            )
        console.print(table)
        console.print(f"[green]Trade & Rebalance Summary:[/green] {trade_stats}")
        if strategy.rebalance_log:
            console.print("[cyan]Last 5 Rebalance Allocations:[/cyan]")
            for entry in strategy.rebalance_log[-5:]:
                console.print(f"  {entry['date']}: {entry['weights']}")
        console.print(f"[green]Saved tearsheet:[/green] {out_png}")
        console.print(f"[green]Saved JSON audit:[/green] {out_json}")

        engine.dispose()
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Run parameter sensitivity and Walk-Forward")
    if parser.parse_args().audit:
        from quant_lab.runners.audit_baselines import run_audit

        run_audit("etf")
    else:
        run_etf_backtest()


if __name__ == "__main__":
    main()
