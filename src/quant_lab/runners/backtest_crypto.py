"""CLI runner: Crypto Multi-Asset Trend CTA backtest in NautilusTrader with IS/OOS audit."""

from __future__ import annotations

import argparse

import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FillModel, MakerTakerFeeModel
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.enums import AccountType, BarAggregation, OmsType
from nautilus_trader.model.objects import Money
from rich.console import Console
from rich.table import Table

from quant_lab.analytics import save_tearsheet, summarize_trades
from quant_lab.config import (
    CRYPTO_OOS_SPLIT,
    CRYPTO_TIMEFRAME,
    CRYPTO_UNIVERSE,
    REPORTS_DIR,
    ensure_dirs,
)
from quant_lab.data.store import MarketStore
from quant_lab.instruments import (
    BINANCE_VENUE,
    df_to_nautilus_bars,
    make_bar_type,
    make_binance_spot_instrument,
)
from quant_lab.strategies.crypto_cta import CryptoTrendCTAConfig, CryptoTrendCTAStrategy


def run_crypto_backtest(initial_usdt: float = 100_000.0) -> None:
    ensure_dirs()
    console = Console()
    store = MarketStore()

    try:
        engine = BacktestEngine(
            config=BacktestEngineConfig(
                trader_id="QL-CRYPTO-BT-001",
                logging=LoggingConfig(log_level="ERROR"),
            )
        )
        engine.add_venue(
            venue=BINANCE_VENUE,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(initial_usdt, USDT)],
            fee_model=MakerTakerFeeModel(),
            fill_model=FillModel(
                prob_fill_on_limit=0.5,
                prob_slippage=1.0,
                random_seed=42,
            ),
            bar_execution=True,
        )

        bar_type_strs: list[str] = []
        btc_close: pd.Series | None = None

        for asset in CRYPTO_UNIVERSE:
            df = store.load_crypto(asset.nautilus_symbol, CRYPTO_TIMEFRAME)
            if df.empty:
                raise RuntimeError(f"No crypto data for {asset.nautilus_symbol}. Run `uv run ql-fetch` first.")

            inst = make_binance_spot_instrument(asset, maker_fee="0.001", taker_fee="0.001")
            bt = make_bar_type(inst.id, step=4, aggregation=BarAggregation.HOUR)
            bars = df_to_nautilus_bars(df, bt, inst)

            engine.add_instrument(inst)
            engine.add_data(bars)
            bar_type_strs.append(str(bt))

            if asset.nautilus_symbol == "BTCUSDT":
                btc_close = df["close"].copy()

        strategy = CryptoTrendCTAStrategy(
            config=CryptoTrendCTAConfig(
                bar_types=tuple(bar_type_strs),
                venue_name="BINANCE",
            )
        )
        engine.add_strategy(strategy)

        console.print("[bold cyan]Running NautilusTrader Crypto CTA Backtest (BTC/ETH/SOL 4h, 0.1% fee + slippage)...[/bold cyan]")
        engine.run()

        strat_eq = strategy.get_equity_series()
        positions_df = engine.trader.generate_positions_report()
        orders_df = engine.trader.generate_order_fills_report()
        trade_stats = summarize_trades(positions_df)
        trade_stats["filled_orders"] = int(len(orders_df)) if orders_df is not None else 0

        assert btc_close is not None
        out_png = REPORTS_DIR / "crypto_cta_tearsheet.png"
        out_json = REPORTS_DIR / "crypto_cta_audit.json"

        metrics = save_tearsheet(
            title="Crypto Multi-Asset Trend CTA (BTC/ETH/SOL 4h | NautilusTrader | 10 bps fee)",
            strategy_equity=strat_eq,
            benchmark_equity=btc_close,
            benchmark_name="BTC Buy & Hold",
            oos_split=CRYPTO_OOS_SPLIT,
            periods_per_year=365,
            out_png=out_png,
            out_json=out_json,
            extra_summary=trade_stats,
        )

        table = Table(title="Crypto CTA Backtest Audit (Daily Wallet Balance Basis)")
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
        console.print(f"[green]Closed Positions Summary:[/green] {trade_stats}")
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

        run_audit("crypto")
    else:
        run_crypto_backtest()


if __name__ == "__main__":
    main()
