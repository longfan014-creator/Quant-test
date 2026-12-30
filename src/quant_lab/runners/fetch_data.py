"""CLI entrypoint to sync both Crypto (Binance) and A-Share ETF (AKShare) into DuckDB."""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.table import Table

from quant_lab.data.crypto_fetcher import sync_crypto_universe
from quant_lab.data.etf_fetcher import sync_etf_universe
from quant_lab.data.store import MarketStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Crypto (Binance) and A-Share ETF data into DuckDB")
    parser.add_argument("--crypto-only", action="store_true", help="Only fetch Binance crypto bars")
    parser.add_argument("--etf-only", action="store_true", help="Only fetch A-share ETF bars")
    parser.add_argument("--etf-source", choices=["tx", "sina", "em"], default="tx", help="AKShare ETF data source")
    args = parser.parse_args()

    console = Console()
    store = MarketStore()
    try:
        if not args.etf_only:
            console.print("[bold cyan]Fetching Binance Spot 4h OHLCV (BTC, ETH, SOL)...[/bold cyan]")
            c_counts = sync_crypto_universe(store)
            console.print(f"  Upserted crypto bars: {c_counts}")

        if not args.crypto_only:
            console.print(f"[bold cyan]Fetching A-Share & Cross-Border ETF daily bars (source={args.etf_source})...[/bold cyan]")
            e_counts = sync_etf_universe(store, source=args.etf_source)
            console.print(f"  Upserted ETF bars:    {e_counts}")

        store.export_parquet()
        c_sum, e_sum = store.summary()

        for title, df in (("Crypto DuckDB Summary", c_sum), ("A-Share ETF DuckDB Summary", e_sum)):
            table = Table(title=title)
            for col in df.columns:
                table.add_column(str(col))
            for _, row in df.iterrows():
                table.add_row(*[str(v) for v in row.values])
            console.print(table)
    finally:
        store.close()


if __name__ == "__main__":
    main()
