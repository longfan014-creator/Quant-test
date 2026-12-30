"""Public market observations for the desk only. No ledger or strategy dependencies."""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import aiohttp

from quant_lab.config import DATA_DIR

CACHE = DATA_DIR / "desk_microstructure"
TTL = 60
BAR_MS = 900_000
FOUR_HOURS = 16 * BAR_MS
FEEDS = {
    "open_interest": ("/futures/data/openInterestHist", "sumOpenInterest"),
    "taker_ratio": ("/futures/data/takerlongshortRatio", "buySellRatio"),
    "account_ratio": ("/futures/data/globalLongShortAccountRatio", "longShortRatio"),
    "profile": ("/fapi/v1/klines", None),
}
_memory = {}
_pending = {}


def number(x):
    v = float(x)
    if not math.isfinite(v) or v < 0:
        raise ValueError("Invalid value")
    return v


def volume_profile(rows, bins=40):
    """Spread each bar's base volume by price overlap, then grow a contiguous 70% area."""
    if len(rows) != 288:
        raise ValueError("Incomplete 72h period")
    bars = []
    for row in rows:
        ts = int(row[0])
        o, high, low, close, vol = map(number, row[1:6])
        if (ts <= 0 or ts % BAR_MS or int(row[6]) != ts + BAR_MS - 1
                or (bars and ts != bars[-1][0] + BAR_MS)
                or not 0 < low <= min(o, close) <= max(o, close) <= high):
            raise ValueError("Invalid candle")
        bars.append((ts, low, high, vol))
    lo, hi = min(b[1] for b in bars), max(b[2] for b in bars)
    if lo == hi:
        bins = 1
    width = (hi - lo) / bins
    edges = [lo + i * width for i in range(bins)] + [hi]
    volumes = [0.] * bins
    for _, low, high, volume in bars:
        if high == low:
            idx = min(int((low - lo) / width), bins - 1) if width else 0
            volumes[idx] += volume
        else:
            for i in range(bins):
                overlap = max(0., min(high, edges[i + 1]) - max(low, edges[i]))
                volumes[i] += volume * (overlap / (high - low))
    total = math.fsum(volumes)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Missing volume")
    poc = max(range(bins), key=volumes.__getitem__)
    left = right = poc
    covered = volumes[poc]
    while covered < .70 * total:
        if right + 1 < bins and (not left or volumes[right + 1] > volumes[left - 1]):
            right += 1
            covered += volumes[right]
        else:
            left -= 1
            covered += volumes[left]
    return dict(estimated_from_15m_klines=True, bars=len(rows), start_ms=bars[0][0],
                end_ms=bars[-1][0] + BAR_MS, poc=lo + (poc + .5) * width,
                val=edges[left], vah=edges[right + 1], value_area_fraction=covered / total,
                bins=[dict(low=edges[i], high=edges[i + 1], volume=v) for i, v in enumerate(volumes)])


def parse(feed, raw, symbol, cutoff):
    if not isinstance(raw, list) or not raw:
        raise ValueError("No samples")
    if feed == "profile":
        result = volume_profile(raw)
        if result["end_ms"] != cutoff:
            raise ValueError("Unexpected last close")
        return result
    samples = []
    for row in raw:
        ts = int(row["timestamp"])
        if (row.get("symbol", symbol) != symbol or not 0 < ts <= cutoff
                or ts % FOUR_HOURS or (samples and ts != samples[-1]["timestamp"] + FOUR_HOURS)):
            raise ValueError("Invalid 4h history")
        samples.append(dict(timestamp=ts, value=number(row[FEEDS[feed][1]])))
    if len(samples) != 30:
        raise ValueError("Incomplete 4h history")
    return samples


async def fetch(session, symbol, feed, cutoff):
    path, field = FEEDS[feed]
    params = dict(period="4h", limit=30) if field else dict(interval="15m", limit=288, endTime=cutoff-1)
    async with session.get("https://fapi.binance.com" + path, params=dict(symbol=symbol, **params),
                           allow_redirects=False) as response:
        response.raise_for_status()
        payload = await response.json(content_type=None)
        return payload if field else [row[:7] for row in payload]


def persist(path: Path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(snapshot, f, allow_nan=False)
        except Exception:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


async def read_feed(session, symbol, feed, cutoff, previous):
    path = CACHE / symbol / (feed + ".json")
    try:
        raw = await fetch(session, symbol, feed, cutoff)
        data = parse(feed, raw, symbol, cutoff)
        now = int(time.time() * 1000)
        snapshot = dict(symbol=symbol, cutoff=cutoff, fetched_ms=now, rows=raw)
        try:
            await asyncio.to_thread(persist, path, snapshot)
        except (OSError, ValueError, TypeError):
            pass
        return data, now, "live"
    except Exception:
        if previous and previous[0] is not None:
            return previous[0], previous[1], "cached"
        try:
            saved = json.loads(await asyncio.to_thread(path.read_text, encoding="utf8"))
            stamp = int(saved["fetched_ms"])
            if saved["symbol"] == symbol and 0 < saved["cutoff"] <= cutoff and 0 < stamp <= time.time()*1000:
                return parse(feed, saved["rows"], symbol, saved["cutoff"]), stamp, "cached"
        except Exception:
            pass
        return None, None, "unavailable"


def response(symbol, feeds):
    output = dict(symbol=symbol, estimated_from_15m_klines=True, period="4h", sources={})
    for name in FEEDS:
        value, stamp, state = feeds.get(name, (None, None, "unavailable"))
        output[name] = value
        output["sources"][name] = dict(status=state, fetched_ms=stamp)
    output["degraded"] = any(s["status"] != "live" for s in output["sources"].values())
    oi = output["open_interest"]
    change = (oi[-1]["value"] / oi[-2]["value"] - 1) * 100 if oi and oi[-2]["value"] else None
    output["oi_change_pct"] = change if change is not None and math.isfinite(change) else None
    return output


async def _refresh(symbol, old):
    cutoff = int(time.time() * 1000) // BAR_MS * BAR_MS
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4.8), trust_env=False) as session:
        results = await asyncio.gather(*(read_feed(session, symbol, k, cutoff, old.get(k)) for k in FEEDS))
    feeds = dict(zip(FEEDS, results, strict=True))
    _memory[symbol] = (time.monotonic(), feeds)
    return feeds


async def snapshot(symbol):
    """Coalesce concurrent requests per symbol on the server's event loop."""
    stamp, old = _memory.get(symbol, (-math.inf, {}))
    if time.monotonic() - stamp < TTL:
        return response(symbol, old)
    key = (asyncio.get_running_loop(), symbol)
    if key not in _pending:
        task = asyncio.create_task(_refresh(symbol, old))
        _pending[key] = task
        task.add_done_callback(lambda _: _pending.pop(key, None))
    try:
        return response(symbol, await asyncio.shield(_pending[key]))
    except Exception:
        return response(symbol, {k: (v, ts, "cached" if v else "unavailable") for k, (v, ts, _) in old.items()})
