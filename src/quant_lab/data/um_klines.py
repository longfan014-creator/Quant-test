"""Incremental USD-M trade candles for QL Desk, separate from frozen backtests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from quant_lab.config import CRYPTO_START_DATE, CRYPTO_UNIVERSE, DATA_DIR

SYMBOLS = tuple(asset.nautilus_symbol for asset in CRYPTO_UNIVERSE)
STEP = pd.Timedelta(hours=4)
PAGE = 499
OHLCV = ["open", "high", "low", "close", "volume"]
CACHE = "desk-4h.parquet"


def _archive(folder, symbol):
    paths = sorted(folder.glob(f"{symbol}-4h-????-??.parquet"))
    if not paths:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"), columns=OHLCV,
                            dtype=float)
    frame = pd.read_parquet(paths, columns=["timestamp", *OHLCV]).set_index("timestamp").sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"{symbol} 永续月档存在重复时间")
    return frame


def _cache(path):
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=["symbol", "timestamp", *OHLCV, "closed", "observed_at"])


def load(symbol, data_dir):
    """Monthly archives supersede matching REST samples after an archive refresh."""
    folder = data_dir / "binance_um" / "klines"
    archive = _archive(folder, symbol)
    archive["closed"] = True
    cache = _cache(folder / CACHE)
    extra = cache.loc[cache.symbol == symbol].set_index("timestamp")
    observed = None
    if not extra.empty:
        observed = extra.observed_at.max()
        extra = extra.loc[~extra.index.isin(archive.index), [*OHLCV, "closed"]]
        archive = pd.concat([archive, extra]).sort_index()
    return archive, observed


def _download(symbol, expected, get):
    """Request contiguous runs only. Reject truncated pages and unexpected bar clocks."""
    parts = []
    splits = np.flatnonzero(expected[1:] - expected[:-1] != STEP) + 1
    for run in np.split(np.arange(len(expected)), splits):
        for offset in range(0, len(run), PAGE):
            stamps = expected[run[offset:offset+PAGE]]
            rows = get("klines", symbol=symbol, interval="4h",
                       startTime=stamps[0].value // 1_000_000,
                       endTime=(stamps[-1] + STEP).value // 1_000_000 - 1, limit=len(stamps))
            if not isinstance(rows, list) or len(rows) != len(stamps):
                raise ValueError(f"{symbol} 永续 K 线缺失，起始 {stamps[0]}")
            try:
                opens = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
                ends = pd.to_datetime([int(r[6]) + 1 for r in rows], unit="ms", utc=True)
                values = np.asarray([r[1:6] for r in rows], dtype=float)
            except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{symbol} 永续 K 线响应异常") from exc
            if not (opens == stamps).all() or not (ends == stamps + STEP).all():
                raise ValueError(f"{symbol} 永续 K 线时间不连续")
            o, h, low, c, volume = values.T
            if (not np.isfinite(values).all() or (low <= 0).any() or (volume < 0).any()
                    or (h < np.maximum(o, c)).any() or (low > np.minimum(o, c)).any()):
                raise ValueError(f"{symbol} 永续 OHLCV 无效")
            parts.append(pd.DataFrame(values, index=stamps, columns=OHLCV))
    return pd.concat(parts)


def sync(now, get, *, data_dir=DATA_DIR, start=CRYPTO_START_DATE):
    """Refresh the open slot on every run. Re-fetch it after close before it becomes final."""
    now = now.tz_convert("UTC")
    slot = now.floor(STEP)
    expected = pd.date_range(pd.to_datetime(start, utc=True), slot, freq=STEP, name="timestamp")
    folder = data_dir / "binance_um" / "klines"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / CACHE
    saved = _cache(path)
    if not saved.empty and saved.observed_at.max() > now:
        raise ValueError("永续缓存时间晚于本次同步时间")

    def update(symbol):
        archive = _archive(folder, symbol)
        # Only closed monthly records are final. Never promote a stale partial candle.
        needed = expected.difference(archive.index[archive.index < slot])
        old = saved.loc[(saved.symbol == symbol) & saved.closed.eq(True)].set_index("timestamp")
        old = old.loc[old.index.isin(needed) & (old.index < slot)]
        missing = needed.difference(old.index)
        new = _download(symbol, missing, get)
        new["symbol"] = symbol
        new["closed"] = new.index < slot
        new["observed_at"] = now
        result = pd.concat([old, new]).sort_index() if not old.empty else new
        if not result.index.is_unique or not result.index.equals(needed):
            raise ValueError(f"{symbol} 永续 K 线校验失败")
        return result.rename_axis("timestamp").reset_index(), len(new)

    with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
        results = list(pool.map(update, SYMBOLS))
    combined = pd.concat([frame for frame, _ in results], ignore_index=True)
    # All three symbols share one generation. The desk only sees fully written data.
    handle = NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            combined.to_parquet(handle, index=False)
        if path.exists() and pd.read_parquet(path, columns=["observed_at"]).observed_at.max() > now:
            raise RuntimeError("已有更新的永续行情，请重新同步")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    counts = "、".join(f"{s} {n} 根" for s, (_, n) in zip(SYMBOLS, results))
    return f"USD-M 永续 4h · 更新 {counts} · 截至 {slot.tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M} 开盘（未收盘）"
