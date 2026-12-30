"""Frozen six-ETF calendar with four additional mainland-listed instruments."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from quant_lab.config import DATA_DIR, ETF_UNIVERSE, EtfAsset
from quant_lab.data.store import MarketStore
from quant_lab.runners.etf_daily_signal import CN, fetch_increment

ADDITIONS = (
    EtfAsset("513520", "XSHG", "日经225ETF", "overseas"),
    EtfAsset("513030", "XSHG", "德国DAX ETF", "overseas"),
    EtfAsset("159920", "XSHE", "恒生ETF", "overseas"),
    EtfAsset("159985", "XSHE", "豆粕期货ETF", "commodity"),
)
GLOBAL_ETFS = ETF_UNIVERSE + ADDITIONS
CACHE = DATA_DIR / "parquet" / "global_etfs_hfq.parquet"
# Full-day suspension verified in the SSE announcement 513030_20250123_HU9P.
SUSPENSIONS = {"513030": {"2025-01-23"}}


def extra_history(first, last):
    if CACHE.is_file():
        return pd.read_parquet(CACHE)

    def fetch(asset):
        frame = fetch_increment(asset, "hfq", first, last)
        if frame.empty or frame.index.has_duplicates:
            raise ValueError(f"{asset.code}: missing or duplicate Tencent daily bars")
        return frame.reset_index()

    with ThreadPoolExecutor(max_workers=len(ADDITIONS)) as pool:
        return pd.concat(pool.map(fetch, ADDITIONS), ignore_index=True)


def load_global_frames(calendar):
    """Use only real bars, leaving dates before listing or during suspension absent."""
    store = MarketStore()
    try:
        frames = {asset.code: store.load_etf(asset.code) for asset in ETF_UNIVERSE}
    finally:
        store.close()
    first, last = (pd.Timestamp(d.date(), tz=CN) for d in (calendar[0], calendar[-1]))
    extra = extra_history(first, last)
    for asset in ADDITIONS:
        frame = extra.loc[extra["symbol"].eq(asset.code)].set_index("timestamp").sort_index()
        frames[asset.code] = frame
    coverage = []
    for asset in GLOBAL_ETFS:
        frame = frames[asset.code]
        frame = frame.loc[frame.index.normalize().isin(calendar)].copy()
        days = frame.index.normalize()
        prices = frame[["open", "close", "low", "high"]]
        if (len(frame) < 61 or days.has_duplicates or days[-1] != calendar[-1]
                or not np.isfinite(prices).all().all() or not prices.gt(0).all().all()
                or (frame["close"].pct_change(fill_method=None).abs() > .21).any()):
            raise ValueError(f"{asset.code}: ETF history failed coverage or adjustment checks")
        missing = calendar[calendar >= days[0]].difference(days)
        if set(missing.strftime("%Y-%m-%d")) - SUSPENSIONS.get(asset.code, set()):
            raise ValueError(f"{asset.code}: unverified trading gaps {missing}")
        if asset in ETF_UNIVERSE and not days.equals(calendar):
            raise ValueError(f"{asset.code}: frozen six-ETF calendar differs from market data")
        frames[asset.code] = frame
        coverage.append(dict(symbol=asset.code, name=asset.name, bucket=asset.category, bars=len(frame),
                             first=days[0].date(), first_eligible=days[60].date(), last=days[-1].date(),
                             gaps=",".join(missing.strftime("%Y-%m-%d"))))
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        extra.to_parquet(CACHE, index=False)
    return frames, pd.DataFrame(coverage)
