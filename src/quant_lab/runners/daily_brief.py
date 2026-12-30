"""Refresh both paper accounts once and update today's Obsidian journal card."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, time
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import duckdb
import pandas as pd
import requests

from quant_lab.config import PROJECT_ROOT
from quant_lab.data import um_klines
from quant_lab.data.market_http import market_get
from quant_lab.runners import etf_daily_signal as etf
from quant_lab.runners import paper_futures as futures
from quant_lab.runners.hithink_collect import DB as HITHINK_DB

ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist-90d.xml"
JOURNAL = PROJECT_ROOT / "TRADING_JOURNAL.md"


@dataclass(frozen=True)
class ExchangeRates:
    current: float
    previous: float
    day: date
    previous_day: date


def exchange_rates(day):
    response = market_get(ECB_URL, timeout=(5, 12))
    response.raise_for_status()
    quotes = {}
    for node in ElementTree.fromstring(response.content).iter():
        if "time" not in node.attrib:
            continue
        observed = date.fromisoformat(node.attrib["time"])
        rates = {child.get("currency"): float(child.attrib["rate"]) for child in node}
        if observed <= day and all(math.isfinite(rates[c]) and rates[c] > 0 for c in ("USD", "CNY")):
            quotes[observed] = rates["CNY"] / rates["USD"]
    if not quotes or min(quotes) >= day or (day - max(quotes)).days > 7:
        raise ValueError("欧洲央行汇率缺失或过期")
    current = max(quotes)
    previous = max(d for d in quotes if d < day)
    if (day - previous).days > 7:
        raise ValueError("缺少昨日可用汇率")
    return ExchangeRates(quotes[current], quotes[previous], current, previous)


def daily_etf(now):
    day = now.normalize()
    if now.time() < time(15, 10):
        day -= pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    # A collector run may have confirmed a weekday holiday. The brief also runs independently.
    if day == now.normalize() and HITHINK_DB.exists():
        try:
            with duckdb.connect(str(HITHINK_DB), read_only=True) as db:
                calendar = db.execute("SELECT latest_session FROM ths_calendar_checks WHERE checked_day=?",
                                      [day.date()]).fetchone()
            if calendar and calendar[0] < day.date():
                day = pd.Timestamp(calendar[0], tz=etf.CN)
        except (duckdb.IOException, duckdb.CatalogException):
            pass
    result = etf.run_signal(day)
    if day.date() != now.date():
        return etf.EtfSummary(result.day, result.equity, result.equity, result.positions,
                              result.weights, result.orders, result.provisional)
    return result


def pnl(current, previous, unit):
    if previous is None or previous <= 0:
        return "缺少日初记录"
    return f"{current - previous:+,.2f} {unit}（{current / previous - 1:+.2%}）"


def render_card(now, crypto, funds, fx):
    total = funds.equity + crypto.equity * fx.current
    previous = None
    translation = ""
    if crypto.opening_equity is not None and funds.opening_equity is not None:
        previous = funds.opening_equity + crypto.opening_equity * fx.previous
        translation = f"　其中汇兑 {crypto.opening_equity * (fx.current - fx.previous):+,.2f} 元"
    held = "、".join(f"{s} {qty:,} 份" for s, qty in funds.positions.items() if qty) or "空仓"
    target = "、".join(f"{s} {etf.NAMES[s]} {w:.1%}" for s, w in funds.weights.items() if w > 0) or "现金"
    orders = "、".join(f"{'买入' if qty > 0 else '卖出'} {s} {abs(qty):,} 份" for s, qty in funds.orders)
    prices = "后复权暂估" if funds.provisional else "正式后复权"
    positions = "、".join(f"{s.removesuffix('USDT')} {q:+g}" for s, q in crypto.positions.items())
    return "\n".join([
        f"### {now.date()}（周{'一二三四五六日'[now.weekday()]}） · 模拟盘日报",
        "",
        f"**组合净值 {total:,.2f} 元**　当日盈亏 **{pnl(total, previous, '元')}**{translation}",
        "",
        f"- **永续 CTA**　{crypto.equity:,.2f} USDT　当日 {pnl(crypto.equity, crypto.opening_equity, 'USDT')}",
        f"  - 持仓 {positions}　今日资金费 {crypto.funding:+,.2f} USDT　今日强平 {crypto.liquidations} 笔",
        f"  - 今日已同步 {crypto.synced_today} 根 4h K 线，本次补账发现强平 {crypto.replay_liquidations} 笔",
        f"- **6-ETF 轮动**　{funds.equity:,.2f} 元　当日 {pnl(funds.equity, funds.opening_equity, '元')}",
        f"  - {funds.day} 收盘 · {prices} · 闸门通过　持仓 {held}",
        f"  - 目标 {target}　下个交易日开盘{orders or '无需调仓'}",
        f"- **折算**　北京时间 {now:%H:%M:%S} · 1 USDT 按 1 USD 估算 · ECB {fx.day} 汇率 "
        f"{fx.current:.5f} 元/美元 · 日初采用 {fx.previous_day} 的 {fx.previous:.5f} 元/美元",
    ])


def update_journal(path, day, card):
    start = f"<!-- ql-daily-brief {day} -->"
    stop = f"<!-- /ql-daily-brief {day} -->"
    path.parent.mkdir(parents=True, exist_ok=True)
    original = path.read_bytes() if path.exists() else b""
    text = original.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    block = f"{start}\n{card}\n{stop}".replace("\n", newline)
    if start in text or stop in text:
        if text.count(start) != 1 or text.count(stop) != 1 or text.index(start) >= text.index(stop):
            raise ValueError("日报标记损坏，请检查日志中的 ql-daily-brief 标记")
        text = text[:text.index(start)] + block + text[text.index(stop) + len(stop):]
    else:
        prompts = ["", "- **执行与滑点感受**　", "- **心态与纪律打分**　__ / 5", "- **一句话复盘**　", ""]
        text += newline * 2 + block + newline + newline.join(prompts)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as handle:
        temporary = Path(handle.name)
        handle.write(text.encode("utf-8"))
    try:
        if (path.read_bytes() if path.exists() else b"") != original:
            raise RuntimeError("日志刚被修改，请重跑日报以保留手写内容")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, default=JOURNAL)
    parser.add_argument("--klines-only", action="store_true", help="仅同步三币 4h USD-M 永续行情，跳过账本和日报")
    args = parser.parse_args()
    now = pd.Timestamp.now(tz=etf.CN)
    # A chart feed outage must not suppress paper settlement or a valid journal entry.
    chart_error = None
    try:
        print(um_klines.sync(now, futures.BinanceFuturesHistory._get), flush=True)
    except (requests.RequestException, ValueError, RuntimeError, OSError) as error:
        chart_error = f"永续 K 线未更新，保留上次缓存。{error}"
    if args.klines_only:
        if chart_error:
            parser.exit(1, chart_error + "\n")
        return
    values, failed = {}, []
    for name, action in (("永续", lambda: futures.sync_once(now=now)),
                         ("ETF", lambda: daily_etf(now)), ("汇率", lambda: exchange_rates(now.date()))):
        try:
            values[name] = action()
            if name == "永续":
                print(futures.format_summary(values[name]), flush=True)
        except (requests.RequestException, ValueError, RuntimeError, KeyError, duckdb.Error,
                OSError, ElementTree.ParseError) as error:
            failed.append(f"{name} · {error}")
    if failed:
        if chart_error:
            failed.append(chart_error)
        parser.exit(1, "日报数据暂不完整。已完成的账本可安全重跑。\n" + "\n".join(failed) + "\n")
    card = render_card(now, values["永续"], values["ETF"], values["汇率"])
    update_journal(args.journal, now.date(), card)
    print(card)
    print(f"已更新 {args.journal}")
    if chart_error:
        parser.exit(1, chart_error + "\n")


if __name__ == "__main__":
    main()
