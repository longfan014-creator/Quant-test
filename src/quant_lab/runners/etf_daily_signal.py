"""6 只 ETF 的中文收盘指令、整手次日开盘结算和日净值。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import requests

from quant_lab.config import DATA_DIR, DB_PATH, ETF_SAFE_ASSET, ETF_START_DATE, ETF_UNIVERSE, REPORTS_DIR
from quant_lab.data.market_http import market_get
from quant_lab.data.store import MarketStore
from quant_lab.paper_ledger import PaperBatch, PaperJournal
from quant_lab.strategies.etf_rotation import EtfRotationConfig, rotation_view

CN = "Asia/Shanghai"
SYMBOLS = tuple(asset.code for asset in ETF_UNIVERSE)
NAMES = {asset.code: asset.name for asset in ETF_UNIVERSE}
CONFIG = EtfRotationConfig(bar_types=(), safe_instrument_id=f"{ETF_SAFE_ASSET}.CN_ETF")
QUOTE = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
RAW_QUOTE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
COST = 0.00015
OHLC = ["open", "high", "low", "close"]
FEE_BUFFER = .04
PAPER_DB = DATA_DIR / "etf_paper_ledger.duckdb"
SETTINGS = {"model": "etf-raw-lots-v1", "capital": 500_000, "symbols": list(SYMBOLS)}


class DataGate(ValueError):
    pass


def fetch_increment(asset, adjustment, start, end):
    symbol = ("sh" if asset.exchange == "XSHG" else "sz") + asset.code
    suffix = "hfq" if adjustment == "hfq" else ""
    max_points = min(640, (end - start).days + 4)
    if (end - start).days > 620:
        first_end = start + pd.Timedelta(days=620)
        return pd.concat([fetch_increment(asset, adjustment, start, first_end),
                          fetch_increment(asset, adjustment, first_end + pd.Timedelta(days=1), end)])
    args = {"param": f"{symbol},day,{start.date()},{end.date()},{max_points},{suffix}"}
    if adjustment == "hfq":
        args["_var"] = "ql_etf"
    response = market_get(QUOTE if suffix else RAW_QUOTE, params=args, timeout=(2.5, 3.5))
    response.raise_for_status()
    payload = response.text.lstrip()
    if not payload.startswith("{"):
        payload = payload.split("=", 1)[1].strip().rstrip(";")
    series = json.loads(payload)["data"][symbol]
    rows = series.get("hfqday") or series.get("day", []) if suffix else series.get("day", [])
    if not rows:
        raise DataGate(f"{asset.code} 无 {adjustment} 行情")
    quote = series.get("qt", {}).get(symbol, ())
    formatted = [row[:6] + [row[8] if len(row) > 8 else 0] for row in rows]
    quote_fallback = False
    if not suffix and len(quote) > 34:
        quote_at = pd.to_datetime(quote[30], format="%Y%m%d%H%M%S", errors="coerce")
        if (pd.notna(quote_at) and quote_at.date() == end.date() and quote_at.time() >= time(9, 30)
                and not any(row[0] == str(end.date()) for row in formatted)):
            formatted.append([str(end.date()), quote[5], quote[3], quote[33], quote[34], quote[6], 0])
            quote_fallback = True
    data = pd.DataFrame(formatted,
                        columns=["date", "open", "close", "high", "low", "volume", "amount"])
    date = pd.to_datetime(data.pop("date"), errors="raise")
    data = data.apply(pd.to_numeric, errors="coerce")
    data["volume"] *= 100
    data["amount"] *= 10_000
    data["timestamp"] = (date + pd.Timedelta(hours=15)).dt.tz_localize(CN).dt.tz_convert("UTC")
    data = data.set_index("timestamp").sort_index()
    day = data.index.tz_convert(CN).normalize()
    data = data.loc[(day >= start) & (day <= end)]
    if len(quote) > 30:
        data.attrs["reference_close"] = quote[4]
        data.attrs["quote_time"] = quote[30]
    data.attrs["quote_fallback"] = quote_fallback
    return data.assign(symbol=asset.code, exchange=asset.exchange, adjust=adjustment)


def validate_prices(symbol, frame, recent_from=None, *, open_only=None):
    if not frame.index.is_unique:
        raise DataGate(f"{symbol} 有重复日期")
    series = frame.sort_index()
    closes = series["close"].shift()
    sample = series if recent_from is None else series.loc[series.index >= recent_from]
    if sample.empty:
        raise DataGate(f"{symbol} 缺少待校验数据")
    values = sample[OHLC]
    if not np.isfinite(values.to_numpy()).all() or not values.gt(0).all().all():
        raise DataGate(f"{symbol} 存在非正或无效价格")
    ratios = sample[["open", "close"]].div(closes.reindex(sample.index), axis=0) - 1
    if open_only is not None and open_only in ratios.index:
        ratios.loc[open_only, "close"] = 0
    suspect = ratios.abs().gt(.21).any(axis=1)
    if suspect.any():
        bad = ratios.loc[suspect].iloc[0]
        raise DataGate(f"{symbol} {ratios.index[suspect][0].date()} 涨跌幅异常 {bad.abs().max():.2%}，阈值 21%")


def provisional_hfq(symbol, adjusted, raw, quote_attrs, stamp):
    """Use an unchanged recent adjustment factor after checking the exchange's previous close."""
    previous = raw.index[raw.index < stamp]
    if len(previous) < 5 or previous[-1] not in adjusted.index:
        raise DataGate(f"{symbol} 无足够的已发布后复权参照")
    at = pd.to_datetime(quote_attrs.get("quote_time"), format="%Y%m%d%H%M%S", errors="coerce")
    if pd.isna(at) or at.date() != stamp.tz_convert(CN).date() or at.time() < time(15):
        raise DataGate(f"{symbol} 原始收盘报价尚未确认")
    ref = pd.to_numeric(quote_attrs.get("reference_close"), errors="coerce")
    if not np.isfinite(ref) or abs(float(ref) - raw.at[previous[-1], "close"]) > .000001:
        raise DataGate(f"{symbol} 报价昨收与历史原始价格不一致，可能有除权")
    common = adjusted.index.intersection(previous)[-5:]
    factors = adjusted.loc[common, "close"] / raw.loc[common, "close"]
    if len(factors) < 5 or (factors / factors.iloc[-1] - 1).abs().max() > .0075:
        raise DataGate(f"{symbol} 后复权因子近期变动，等待正式后复权")
    row = raw.loc[[stamp]].copy()
    row[OHLC] = row[OHLC] * factors.iloc[-1]
    return pd.concat([adjusted, row])


def load_daily(store, day, pending, *, offline=False, opening=False, since=None):
    cutoff = day.normalize()
    recent = (cutoff - pd.Timedelta(days=10)).tz_convert("UTC")
    from_stamp = min(recent, pd.Timestamp(pending["day"], tz=CN).tz_convert("UTC")) if pending else recent
    if since:
        from_stamp = min(from_stamp, pd.Timestamp(since, tz=CN).tz_convert("UTC"))
    from_day = from_stamp.tz_convert(CN).normalize()
    close_stamp = (cutoff + pd.Timedelta(hours=15)).tz_convert("UTC")
    adjustments = ("raw",) if opening else ("raw", "hfq")
    keys = [(asset, adjust) for asset in ETF_UNIVERSE for adjust in adjustments]
    downloaded = {}
    if not offline:
        with ThreadPoolExecutor(max_workers=len(keys)) as pool:
            frames = pool.map(lambda job: fetch_increment(*job, from_day, cutoff), keys)
            downloaded = {(asset.code, adjust): batch for (asset, adjust), batch in zip(keys, frames)}
    combined, to_store, delayed = {}, [], []
    for asset, adjust in keys:
        code = asset.code
        cached = store.load_etf(code, adjust, start=str((from_day - pd.Timedelta(days=14)).tz_convert("UTC")) if adjust == "raw" else None)
        batch = downloaded.get((code, adjust))
        if batch is not None and not batch.index.is_unique:
            raise DataGate(f"{code} 上游返回重复日期")
        if not opening and adjust == "raw" and batch is not None and batch.attrs.get("quote_fallback"):
            stamp = pd.to_datetime(batch.attrs["quote_time"], format="%Y%m%d%H%M%S")
            if stamp.time() < time(15):
                raise DataGate(f"{code} 原始收盘报价尚未确认")
        previous = cached if batch is None or batch.empty else pd.concat([cached.loc[~cached.index.isin(batch.index)], batch])
        if previous.empty:
            raise DataGate(f"{code} 无 {adjust} 数据")
        frame = previous.loc[previous.index <= close_stamp].sort_index()
        if adjust == "hfq" and not offline and close_stamp not in frame.index:
            frame = provisional_hfq(code, frame, combined[(code, "raw")], downloaded[(code, "raw")].attrs, close_stamp)
            delayed.append(code)
        validate_prices(code, frame, from_stamp, open_only=close_stamp if opening else None)
        if close_stamp not in frame.index or (adjust == "raw" and not offline and close_stamp not in batch.index):
            raise DataGate(f"{code} 的 {adjust} 尚无当日行情")
        combined[(code, adjust)] = frame
        if batch is not None:
            fresh = batch.loc[~batch.index.isin(cached.index)]
            if opening:
                fresh = fresh.loc[fresh.index < close_stamp]
            if not fresh.empty:
                to_store.append(fresh.reset_index())
    # Validate all instruments first. Derived marks are deliberately absent from the canonical store.
    if to_store:
        store.upsert_etf(pd.concat(to_store, ignore_index=True))
    if delayed:
        print(f"正式后复权尚未更新 {', '.join(delayed)}；今日信号使用昨收与复权因子校验后的暂估价。")
    raw = {s: combined[(s, "raw")] for s in SYMBOLS}
    hfq = {s: combined[(s, "hfq")] for s in SYMBOLS} if not opening else {}
    for s in delayed:
        hfq[s].attrs["provisional"] = True
    return raw, hfq


def order_plan(weights, price, state):
    qty = state["positions"]
    equity = state["cash"] + sum(qty[s] * price[s] for s in SYMBOLS)
    targets = {}
    for s in SYMBOLS:
        target = int(equity * (1 - FEE_BUFFER) * weights[s] // (100 * price[s])) * 100
        drift = abs(weights[s] - qty[s] * price[s] / equity)
        if weights[s] > 0 and drift < CONFIG.min_rebalance_drift:
            target = qty[s]
        targets[s] = target
    changes = [(s, targets[s] - qty[s]) for s in SYMBOLS if targets[s] != qty[s]]
    return sorted(changes, key=lambda order: order[1] > 0)


def settle_pending(state, raw, through):
    plan = state["pending"]
    if not plan:
        return None
    start = pd.Timestamp(plan["day"], tz=CN) + pd.Timedelta(hours=15)
    dates = [frame.index[(frame.index > start) & (frame.index <= through)] for frame in raw.values()]
    first = min((index[0] for index in dates if len(index)), default=None)
    if first is None:
        return None
    if not all(first in index for index in dates):
        raise DataGate("计划后的第一个交易日存在缺失开盘价，暂停结算")
    stamp = first.tz_convert(CN).normalize() + pd.Timedelta(hours=9, minutes=30)
    opening = {s: float(raw[s].at[first, "open"]) for s in SYMBOLS}
    batch = PaperBatch(f"settle:{plan['day']}")
    for symbol, qty in plan["orders"]:
        price = opening[symbol]
        if qty > 0:
            qty = min(qty, int(state["cash"] // (price * (1 + COST) * 100)) * 100)
        if not qty:
            continue
        fee = abs(qty) * price * COST
        state["cash"] -= qty * price + fee
        state["positions"][symbol] += qty
        batch.events.append((stamp, symbol, "fill:open", qty, price, fee))
    equity = state["cash"] + sum(state["positions"][s] * opening[s] for s in SYMBOLS)
    batch.marks.append((stamp, equity, state["cash"]))
    state["pending"] = None
    return batch


def process_day(journal, raw, hfq, day, *, opening=False, targets=None):
    ts = (day.normalize() + pd.Timedelta(hours=15)).tz_convert("UTC")
    state = deepcopy(journal.state) if journal.state else {
        "cash": 500_000.0, "positions": dict.fromkeys(SYMBOLS, 0), "pending": None, "last_close": None,
    }
    batches = []
    settled = settle_pending(state, raw, ts)
    if settled:
        batches.append(settled)
        print(f"已结算 {len(settled.events)} 笔次日开盘纸面成交。")
    if opening:
        if batches:
            journal.commit(state, batches)
        else:
            print("没有待结算纸面订单。")
        return []

    common = hfq[SYMBOLS[0]].index
    for s in SYMBOLS[1:]:
        common = common.intersection(hfq[s].index)
    common = common[(common >= pd.Timestamp(ETF_START_DATE, tz=CN)) & (common <= ts)]
    warmup = max(CONFIG.mom_long, CONFIG.trend_ma, CONFIG.vol_lookback) + 1
    if len(common) < warmup or common[-1] != ts:
        raise DataGate("6 只 ETF 收盘日历未同步或预热不足")
    scores, weights = rotation_view({s: hfq[s].loc[common[-warmup:], "close"] for s in SYMBOLS}, ETF_SAFE_ASSET, CONFIG)
    if targets is not None:
        targets.update(weights)
    prices = {s: float(raw[s].at[ts, "close"]) for s in SYMBOLS}
    today = str(day.date())
    print(f"6-ETF 收盘信号 · {today}")
    for symbol, (score, average, above, _) in scores.items():
        print(f"{symbol} {NAMES[symbol]}  动量 {score:+.3f}  60 日均线 {average:.3f} "
              f"{'线上' if above else '线下'}  目标 {weights[symbol]:.1%}  当前 {state['positions'][symbol]} 份")
    if state["last_close"] == today:
        orders = state["pending"]["orders"] if state["pending"] else []
    else:
        if state["last_close"] is not None and state["last_close"] > today:
            raise DataGate("请求日期早于账本最后已处理收盘")
        orders = order_plan(weights, prices, state) if (len(common) - warmup) % CONFIG.rebalance_days == 0 else []
        state["pending"] = {"day": today, "orders": orders} if orders else None
        state["last_close"] = today
        equity = state["cash"] + sum(state["positions"][s] * prices[s] for s in SYMBOLS)
        batches.append(PaperBatch(f"plan:{today}",
                                  [(ts, s, "order:next_open", q, prices[s], 0.0) for s, q in orders],
                                  [(ts, equity, state["cash"])]))
    if batches:
        journal.commit(state, batches)
    if orders:
        print("下一交易日开盘纸面指令 · 先卖后买")
        for symbol, qty in orders:
            print(f"{'买入' if qty > 0 else '卖出'} {symbol} {NAMES[symbol]} {abs(qty):,} 份")
    else:
        print("下一交易日开盘无需调仓。")
    return orders


@dataclass(frozen=True)
class EtfSummary:
    day: str
    equity: float
    opening_equity: float | None
    positions: dict
    weights: dict
    orders: list
    provisional: bool


def run_signal(day, path=PAPER_DB, market_path=DB_PATH, *, offline=False, opening=False):
    journal = PaperJournal(path, SETTINGS)
    try:
        last = (journal.state or {}).get("last_close")
        store = MarketStore(market_path)
        try:
            raw, hfq = load_daily(store, day, (journal.state or {}).get("pending"),
                                  offline=offline, opening=opening, since=last if not opening else None)
        finally:
            store.close()
        targets = {}
        if last and not opening and last < str(day.date()):
            start = pd.Timestamp(last, tz=CN) + pd.Timedelta(hours=15)
            calendars = [frame.index[frame.index > start] for frame in (*raw.values(), *hfq.values())]
            if not all(dates.equals(calendars[0]) for dates in calendars):
                raise DataGate("上次记账后，六只 ETF 原价与复权交易日不齐")
            for stamp in calendars[0][:-1]:
                process_day(journal, raw, hfq, stamp.tz_convert(CN).normalize())
        orders = process_day(journal, raw, hfq, day, opening=opening, targets=targets)
        if path == PAPER_DB:
            folder = REPORTS_DIR / "etf_paper"
            folder.mkdir(parents=True, exist_ok=True)
            journal.db.execute("SELECT ts,equity,cash FROM journal_nav ORDER BY ts").df().to_csv(folder / "nav.csv", index=False)
        if not opening:
            previous = journal.db.execute("SELECT equity FROM journal_nav WHERE ts<? ORDER BY ts DESC LIMIT 1",
                                          [day.normalize()]).fetchone()
            latest = journal.db.execute("SELECT equity FROM journal_nav ORDER BY ts DESC LIMIT 1").fetchone()
            return EtfSummary(str(day.date()), latest[0], previous[0] if previous else None,
                              journal.state["positions"], targets, orders,
                              any(f.attrs.get("provisional", False) for f in hfq.values()))
    except (ValueError, KeyError, requests.RequestException) as exc:
        batch = PaperBatch(f"gate:{uuid4().hex}", [(pd.Timestamp.now(tz=CN), str(exc), "gate_block", 0.0, 0.0, 0.0)])
        journal.commit(journal.state, [batch])
        raise DataGate(str(exc)) from exc
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PAPER_DB)
    parser.add_argument("--market-db", type=Path, default=DB_PATH)
    parser.add_argument("--settle-open", action="store_true", help="只尝试结算次日开盘纸面订单")
    parser.add_argument("--offline", action="store_true", help="只读本地行情，用于离线验收")
    parser.add_argument("--as-of", help="仅在离线验收中指定历史交易日")
    args = parser.parse_args()
    if args.as_of and not args.offline:
        parser.error("--as-of 需要 --offline")
    now = pd.Timestamp.now(tz=CN)
    day = pd.Timestamp(args.as_of, tz=CN) if args.as_of else now.normalize()
    if not args.offline and (now.weekday() >= 5 or now.time() < (time(9, 30) if args.settle_open else time(15, 10))):
        parser.error("开盘结算请在交易日 09:30 后运行，收盘指令请在 15:10 后运行")
    try:
        run_signal(day, args.db, args.market_db, offline=args.offline, opening=args.settle_open)
    except DataGate as exc:
        parser.exit(2, f"数据闸门触发，已暂停发单及结算。{exc}\n")


if __name__ == "__main__":
    main()
