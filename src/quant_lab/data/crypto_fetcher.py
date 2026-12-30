"""Paginated Binance Spot OHLCV fetcher via CCXT."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import ccxt
import pandas as pd

from quant_lab.config import CRYPTO_START_DATE, CRYPTO_TIMEFRAME, CRYPTO_UNIVERSE
from quant_lab.data.store import MarketStore


def fetch_binance_ohlcv(
    ccxt_symbol: str,
    timeframe: str = CRYPTO_TIMEFRAME,
    start_date: str = CRYPTO_START_DATE,
) -> pd.DataFrame:
    """Fetch complete Binance Spot OHLCV history using paginated public endpoints."""
    exchange = ccxt.binance({"enableRateLimit": True})
    since_ms = exchange.parse8601(f"{start_date}T00:00:00Z")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    all_rows: list[list[float]] = []
    cursor = since_ms
    tf_ms = exchange.parse_timeframe(timeframe) * 1000

    while cursor < now_ms:
        batch = exchange.fetch_ohlcv(ccxt_symbol, timeframe=timeframe, since=cursor, limit=1000)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts <= cursor:
            break
        cursor = last_ts + tf_ms
        if len(batch) < 1000:
            break
        time.sleep(0.08)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        all_rows,
        columns=["timestamp_ms", "open", "high", "low", "close", "volume"],
    )
    df = df.drop_duplicates(subset=["timestamp_ms"]).sort_values("timestamp_ms")

    # Drop the currently forming incomplete bar (anti-lookahead hygiene)
    cutoff_ms = now_ms - tf_ms
    df = df[df["timestamp_ms"] <= cutoff_ms]

    # Store bar CLOSE timestamp (UTC) so NautilusTrader Bar ts_event represents bar completion time
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"] + tf_ms, unit="ms", utc=True)
    df["symbol"] = ccxt_symbol.replace("/", "")
    df["timeframe"] = timeframe
    return df[["symbol", "timeframe", "timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def sync_crypto_universe(store: MarketStore) -> dict[str, int]:
    counts: dict[str, int] = {}
    for asset in CRYPTO_UNIVERSE:
        df = fetch_binance_ohlcv(asset.ccxt_symbol, CRYPTO_TIMEFRAME, CRYPTO_START_DATE)
        counts[asset.nautilus_symbol] = store.upsert_crypto(df)
    return counts
