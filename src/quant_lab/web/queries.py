"""Materialize rows quickly. Never hold a database during another read or analytics."""
import datetime as dt
import json
import math
import re
import statistics
import time
from contextlib import contextmanager
from zoneinfo import ZoneInfo

from quant_lab.config import DATA_DIR

from . import journal

CN = ZoneInfo("Asia/Shanghai")
FUTURES = "paper_futures"
ETF = "etf_paper_ledger"
PIT = "hithink_pit"


class Busy(Exception):
    pass


@contextmanager
def reader(name):
    import duckdb

    for attempt in range(4):
        try:
            conn = duckdb.connect(str(DATA_DIR / f"{name}.duckdb"), read_only=True)
            break
        except duckdb.Error as exc:
            if not any(s in str(exc).lower() for s in (
                    "lock", "another process", "different configuration", "另一个进程", "正在使用", "os error 32")):
                raise
            if attempt == 3:
                raise Busy from exc
            time.sleep(.1)
    try:
        yield conn
    finally:
        conn.close()


def snapshot(db):
    row = db.execute("select snapshot from journal_state where id=1").fetchone()
    return json.loads(row[0]) if row and row[0] else {}


def daily(db):
    return dict(db.execute("select day,equity from journal_daily_nav order by day").fetchall())


def rates():
    # Local FRED archive supplemented by the actual ECB quotes written by daily_brief.
    quotes = {}
    archive = DATA_DIR / "dexchus.parquet"
    if archive.is_file():
        with reader("market") as db:
            for day, rate in db.execute("""
                select cast(timezone('UTC', date) as date), cny_per_usd from read_parquet(?)
                where isfinite(cny_per_usd) and cny_per_usd>0""", [str(archive)]).fetchall():
                quotes[day] = (rate, "DEXCHUS")
    for row in journal.entries():
        for day, rate in re.findall(r"(?:ECB |日初采用 )(\d{4}-\d\d-\d\d) (?:汇率 |的 )(\d+\.\d+)", row["brief"]):
            if 0 < float(rate) < math.inf:
                quotes[dt.date.fromisoformat(day)] = (float(rate), "ECB")
    return quotes


def correlation(futures, etf):
    # Use only matched observations. Weekend carry-forward is for charting, not correlation.
    dates = sorted(futures.keys() & etf.keys())[-31:]
    pairs = [(futures[b] / futures[a] - 1, etf[b] / etf[a] - 1)
             for a, b in zip(dates, dates[1:]) if futures[a] and etf[a]]
    if len(pairs) < 30:
        return dict(value=None, days=len(pairs), reason="样本不足")
    try:
        return dict(value=statistics.correlation(*zip(*pairs)), days=30, reason=None)
    except statistics.StatisticsError:
        return dict(value=None, days=30, reason="收益无波动")


def overview():
    with reader(FUTURES) as db:
        futures = daily(db)
        state = snapshot(db)
        latest = db.execute("select ts,equity from journal_nav order by ts desc limit 1").fetchone()
        as_of = latest[0].astimezone(CN) if latest else None
        if latest:
            futures[as_of.date()] = latest[1]
        midnight = as_of.replace(hour=0, minute=0, second=0, microsecond=0) if as_of else None
        opening = db.execute("select equity from journal_nav where ts=?", [midnight]).fetchone()
        liquidations = db.execute("""
            select count(*) from journal_events where event='fill:liquidation' and ts>=?
        """, [midnight]).fetchone()[0]
    with reader(ETF) as db:
        etf = daily(db)
        funds = snapshot(db)
        gate = db.execute("""
            select ts,symbol from journal_events where event='gate_block' order by ts desc limit 1
        """).fetchone()
    with reader(PIT) as db:
        session, complete, total = db.execute("""
            select max(session),count(*) filter(where state='complete'),greatest(5,count(*)) from ths_runs
            where session=(select max(session) from ths_runs)
        """).fetchone()
    quotes = rates()
    series, base, peaks = [], {}, {}
    crypto = fund = None
    for day in sorted(futures.keys() | etf.keys()):
        crypto, fund = futures.get(day, crypto), etf.get(day, fund)
        if crypto is None or fund is None:
            continue
        fx_day = max((d for d in quotes if d <= day), default=None)
        fx, source = quotes.get(fx_day, (None, None))
        combined = crypto * fx + fund if fx else None
        row = dict(date=day, cny=combined, fx=fx, fx_day=fx_day, fx_source=source,
                   futures_usdt=crypto, etf_cny=fund)
        for key, value in (("futures", crypto), ("etf", fund), ("portfolio", combined)):
            if value is None or not base.setdefault(key, value):
                row[key] = row[key + "_dd"] = None
                continue
            row[key] = value / base[key]
            peaks[key] = max(peaks.get(key, 1), row[key])
            row[key + "_dd"] = row[key] / peaks[key] - 1
        series.append(row)
    last = series[-1] if series else {}
    previous = series[-2] if len(series) > 1 else {}
    cny, fx = last.get("cny"), last.get("fx")
    reference = previous.get("cny")
    if opening and previous and fx and as_of.date() == last["date"]:
        start_fx = max((d for d in quotes if d < last["date"]), default=None)
        if start_fx:
            reference = opening[0] * quotes[start_fx][0] + previous["etf_cny"]
    pnl = cny - reference if cny is not None and reference else None
    return dict(as_of=as_of, series=series, correlation=correlation(futures, etf),
                kpi=dict(cny=cny, usd=cny / fx if fx else None, pnl=pnl,
                         change=pnl / reference if pnl is not None else None,
                         drawdown=last.get("portfolio_dd"), risk_lines=[-.08, -.12]),
                health=dict(cursor=state.get("cursor"), liquidations=liquidations,
                            last_close=funds.get("last_close"),
                            gate_block=dict(time=gate[0], reason=gate[1]) if gate else None,
                            hithink=dict(session=session, complete=complete, total=total)))


def position(state, symbol, fallback):
    from quant_lab.signals.futures_cta_core import BinaryForecast, BASE_TREND

    pos = state.get("sleeves", {}).get(symbol, {}).get("position")
    signal = BinaryForecast(saved=state.get("signals", {}).get(symbol)).before_open()
    price = signal.prev_close if math.isfinite(signal.prev_close) else fallback
    qty = pos["qty"] if pos else 0
    result = dict(qty=qty, price=price, unrealized_pnl=0)
    if qty:
        sign = 1 if qty > 0 else -1
        entry = pos["future_entry"]
        tighter = max if qty > 0 else min
        channel = signal.exit_low if qty > 0 else signal.exit_high
        peak = pos["peak"]
        # open_bar has already advanced the peak for an active slot. A fresh entry
        # must not inherit a high/low from before the position was opened.
        if state.get("active") is False:
            peak = tighter(peak, signal.prev_high if qty > 0 else signal.prev_low)
        stop = peak - sign * BASE_TREND.stop_atr_mult * signal.atr
        candidates = {"atr": stop, "donchian": channel}
        valid = {k: v for k, v in candidates.items() if math.isfinite(v)}
        source = tighter(valid, key=valid.get, default=None)
        effective = valid.get(source)
        if len(valid) == 2 and stop == channel:
            source = "both"
        # isolated_cash + qty * (mark - entry) = 1.5% * abs(qty) * mark
        liquidation = (qty * entry - pos["isolated_cash"]) / (qty - abs(qty) * .015)
        result.update(entry_price=entry, trailing_stop=stop, donchian_stop=channel,
                      effective_stop=effective, stop_source=source, est_liquidation_price=liquidation,
                      stop_buffer=sign * (price - effective) / price if price and price > 0 and effective is not None else None,
                      unrealized_pnl=(price - entry) * qty if price else None)
    return result


def candles(symbol, bars):
    from quant_lab.data.um_klines import load
    from quant_lab.signals.futures_cta_core import BASE_TREND as trend

    frame, observed = load(symbol, DATA_DIR)
    if frame.empty:
        return [], None
    frame["time"] = frame.index.as_unit("s").astype("int64")
    frame["source"] = "um"
    frame["ema120"] = frame.close.ewm(span=trend.ema_period, min_periods=trend.ema_period, adjust=False).mean()
    for label, n in (("entry", trend.entry_lookback), ("exit", trend.exit_lookback)):
        frame[f"donchian_{label}_high"] = frame.high.shift().rolling(n).max()
        frame[f"donchian_{label}_low"] = frame.low.shift().rolling(n).min()
    return frame.tail(bars).to_dict("records"), observed


def crypto(symbol, bars):
    rows, observed = candles(symbol, bars)
    with reader(FUTURES) as db:
        state = snapshot(db)
        funding = db.execute("""
            select coalesce(sum(amount),0) from journal_events where symbol=? and event='funding'
        """, [symbol]).fetchone()[0]
        fills = db.execute("""
            select epoch(ts)::bigint, event, qty, price, amount from journal_events
            where symbol=? and starts_with(event,'fill:') order by ts desc, ordinal desc
        """, [symbol]).fetchall()
    closed = next((row["close"] for row in reversed(rows) if row["closed"]), None)
    positions = {s: position(state, s, closed if s == symbol else None)
                 for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}
    trades = [dict(time=t, event=e, qty=q, price=p, fee=a) for t, e, q, p, a in fills[:30]]
    markers = []
    for t, event, qty, price, _ in reversed(fills):
        slot = t - t % 14400
        if rows and slot < rows[0]["time"]:
            continue
        label = ("开多" if qty > 0 else "开空") if event == "fill:entry" else ("平空" if qty > 0 else "平多")
        markers.append(dict(time=slot, price=price, side="buy" if qty > 0 else "sell",
                            text="强平" if event == "fill:liquidation" else label))
    return dict(symbol=symbol, cursor=state.get("cursor"), candles=rows, observed_at=observed,
                position=positions[symbol],
                positions=positions, funding=funding, trades=trades, markers=markers)


def radar():
    from quant_lab.runners import etf_daily_signal as signal

    config = signal.CONFIG
    symbols = signal.SYMBOLS
    with reader(ETF) as db:
        state = snapshot(db)
        nav = daily(db)
    with reader("market") as db:
        rows = db.execute("""
            select symbol, adjust, cast(timezone('Asia/Shanghai', timestamp) as date), close
            from etf_daily where adjust in ('raw','hfq') and symbol in (select unnest(?))
            and isfinite(close) and close>0 order by timestamp
        """, [list(symbols)]).fetchall()
    adjusted = {s: {} for s in symbols}
    raw = {}
    for symbol, mode, day, price in rows:
        if mode == "raw":
            raw[symbol] = (day, price)
        elif day.isoformat() >= signal.ETF_START_DATE:
            adjusted[symbol][day] = price
    common = sorted(set.intersection(*(set(x) for x in adjusted.values())))
    warmup = max(config.mom_long, config.trend_ma, config.vol_lookback) + 1
    closes = {s: [adjusted[s][d] for d in common[-warmup:]] for s in symbols}
    scores, weights = signal.rotation_view(closes, signal.ETF_SAFE_ASSET, config)
    assets = []
    for s in symbols:
        score, ma, _, strategy_vol = scores.get(s, (None,) * 4)
        prices = closes[s][-config.vol_lookback-1:]
        # rotation_view floors risk at 5% for sizing. Show observed volatility separately.
        vol = (statistics.stdev(b/a - 1 for a, b in zip(prices, prices[1:])) * math.sqrt(252)
               if len(prices) > config.vol_lookback else None)
        price_day, price = raw.get(s, (None, None))
        qty = state.get("positions", {}).get(s, 0)
        assets.append(dict(symbol=s, name=signal.NAMES[s], close=price, close_day=price_day, score=score,
                           ma60=ma, deviation=closes[s][-1] / ma - 1 if ma else None, volatility=vol,
                           strategy_volatility=strategy_vol, weight=weights[s] if scores else None,
                           shares=qty, value=qty * price if price else None))
    window = common[-120:]
    curve = [dict(date=d, **{s: adjusted[s][d] / adjusted[s][window[0]] for s in symbols}) for d in window]
    elapsed = len(common) - warmup
    # Zero is a signal session, even when the resulting order list is empty.
    remaining = -elapsed if elapsed < 0 else (-elapsed) % config.rebalance_days
    return dict(assets=assets, series=curve, days_remaining=remaining, pending=state.get("pending"),
                last_close=state.get("last_close"), equity=next(reversed(nav.values()), None),
                as_of=common[-1] if common else None)


def sentiment(days):
    with reader(PIT) as db:
        pools = db.execute("""
            select session,count(*) filter(where pool='limit-up-pool'),
                   count(*) filter(where pool='limit-break-pool'),count(*) filter(where pool='limit-down-pool')
            from ths_limit_pools group by session order by session desc limit ?
        """, [days]).fetchall()
        valuations = db.execute("""
            select session,median(pe_ttm) filter(where isfinite(pe_ttm) and pe_ttm>0),
                   median(pb_mrq) filter(where isfinite(pb_mrq) and pb_mrq>0)
            from ths_valuations group by session order by session desc limit ?
        """, [days]).fetchall()
        latest = db.execute("select max(session) from ths_runs").fetchone()[0]
        # The same security can have both 1-day and multi-day disclosures.
        ranks = db.execute("""
            select thscode,org_net_value / 100000000 from ths_lhb_institution
            where session=? and range_days=1 and isfinite(org_net_value) order by org_net_value desc, thscode
        """, [latest]).fetchall()
    return dict(session=latest,
                pools=[dict(date=d, limit_up=u, limit_break=b, limit_down=l, seal_rate=u/(u+b) if u+b else None)
                       for d, u, b, l in reversed(pools)],
                valuations=[dict(date=d, pe_ttm=pe, pb_mrq=pb) for d, pe, pb in reversed(valuations)],
                buys=[dict(symbol=s, net=v) for s, v in ranks if v > 0][:10],
                sells=[dict(symbol=s, net=v) for s, v in reversed(ranks) if v < 0][:10])
