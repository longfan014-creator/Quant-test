"""A-Share & Cross-Border ETF daily post-adjusted (hfq) OHLCV fetcher via AKShare."""

from __future__ import annotations

import time
from datetime import datetime

import akshare as ak
import pandas as pd

from quant_lab.config import ETF_START_DATE, ETF_UNIVERSE, EtfAsset
from quant_lab.data.store import MarketStore


def _prefixed_symbol(asset: EtfAsset) -> str:
    prefix = "sh" if asset.exchange == "XSHG" else "sz"
    return f"{prefix}{asset.code}"


def fetch_etf_daily(
    asset: EtfAsset,
    start_date: str = ETF_START_DATE,
    source: str = "tx",
    adjust: str = "hfq",
) -> pd.DataFrame:
    """
    Fetch daily ETF OHLCV via AKShare.

    Defaults to Tencent (`stock_zh_a_hist_tx`, adjust='hfq'):
    - Properly post-adjusts ETF splits/dividends (e.g. 513100 5-for-1 split on 2022-01-14)
    - Avoids EastMoney push2 aggressive IP rate-limiting
    - Keeps prices strictly causal and positive for multi-year backtesting.
    """
    start_ymd = start_date.replace("-", "")
    end_ymd = datetime.now().strftime("%Y%m%d")

    if source == "tx":
        raw = ak.stock_zh_a_hist_tx(
            symbol=_prefixed_symbol(asset),
            start_date=start_ymd,
            end_date=end_ymd,
            adjust=adjust,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        df = raw.copy()
        adj_label = adjust
    elif source == "em":
        raw = ak.fund_etf_hist_em(
            symbol=asset.code,
            period="daily",
            start_date=start_ymd,
            end_date=end_ymd,
            adjust=adjust,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        df = raw.rename(
            columns={
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
            }
        )
        adj_label = adjust
    else:
        raw = ak.fund_etf_hist_sina(symbol=_prefixed_symbol(asset))
        if raw is None or raw.empty:
            return pd.DataFrame()
        df = raw.copy()
        df = df[pd.to_datetime(df["date"]) >= pd.Timestamp(start_date)]
        adj_label = "sina_raw"

    # A-share market closes at 15:00 Asia/Shanghai (07:00 UTC)
    ts_cn = pd.to_datetime(df["date"]) + pd.Timedelta(hours=15)
    df["timestamp"] = ts_cn.dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    df["symbol"] = asset.code
    df["exchange"] = asset.exchange
    df["adjust"] = adj_label

    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = 0.0

    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp")
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df["amount"] = df["amount"].fillna(0.0).clip(lower=0.0)

    return df[
        ["symbol", "exchange", "adjust", "timestamp", "open", "high", "low", "close", "volume", "amount"]
    ].reset_index(drop=True)


def sync_etf_universe(store: MarketStore, source: str = "tx", adjust: str = "hfq") -> dict[str, int]:
    counts: dict[str, int] = {}
    for asset in ETF_UNIVERSE:
        df = fetch_etf_daily(asset, ETF_START_DATE, source=source, adjust=adjust)
        counts[asset.code] = store.upsert_etf(df)
        time.sleep(0.15)
    return counts
