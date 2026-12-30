"""Capture post-close A-share snapshots with first-seen timestamps in DuckDB."""

from __future__ import annotations

import argparse
from datetime import date, time
import json
import math
import os
from pathlib import Path
import re
from time import sleep

import duckdb
import pandas as pd

from quant_lab.config import DATA_DIR
from quant_lab.data.hithink_features import KEY_ENV, POOL_RESOURCES, SHANGHAI, HithinkAPIError, read_api
from quant_lab.runners.hithink_probe import MARKET_LHB, STOCK_LHB, VALUATION, items

DB = DATA_DIR / "hithink_pit.duckdb"
METRICS = ("pe_ttm", "pe_mrq", "pb_mrq", "ps_ttm", "pcf_ttm")
ORG = ("org_buy_value", "org_sell_value", "org_net_value", "org_net_rate", "org_buy_num", "org_sell_num")
POOL_FIELDS = ("name", "last_price", "price_change_ratio_pct", "turnover_ratio_pct", "turnover",
               "continue_day_cnt", "continue_day_text", "is_new", "is_st", "limit_up_reason",
               "limit_up_time", "max_seal_money", "seal_money", "open_times", "first_seal_time",
               "last_seal_time", "first_limit_time", "last_limit_time")
SCHEMA = """
CREATE TABLE IF NOT EXISTS ths_runs (
    session DATE, resource VARCHAR, state VARCHAR, expected INTEGER, received INTEGER,
    checked_at TIMESTAMPTZ, PRIMARY KEY(session, resource)
);
CREATE TABLE IF NOT EXISTS ths_calendar_checks (
    checked_day DATE PRIMARY KEY, latest_session DATE, checked_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS ths_universe (
    session DATE, thscode VARCHAR, available_at TIMESTAMPTZ, PRIMARY KEY(session, thscode)
);
CREATE TABLE IF NOT EXISTS ths_valuations (
    session DATE, thscode VARCHAR, pe_ttm DOUBLE, pe_mrq DOUBLE, pb_mrq DOUBLE,
    ps_ttm DOUBLE, pcf_ttm DOUBLE, source_at TIMESTAMPTZ, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, thscode)
);
CREATE TABLE IF NOT EXISTS ths_limit_pools (
    session DATE, pool VARCHAR, thscode VARCHAR, source_at TIMESTAMPTZ, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, pool, thscode)
);
CREATE TABLE IF NOT EXISTS ths_limit_details (
    session DATE, pool VARCHAR, thscode VARCHAR, detail JSON, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, pool, thscode)
);
CREATE TABLE IF NOT EXISTS ths_lhb_departments (
    session DATE, thscode VARCHAR, range_days INTEGER, departments JSON, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, thscode, range_days)
);
CREATE TABLE IF NOT EXISTS ths_lhb_board (
    session DATE, thscode VARCHAR, range_days INTEGER, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, thscode, range_days)
);
CREATE TABLE IF NOT EXISTS ths_lhb_unmapped (
    session DATE, ticker VARCHAR, range_days INTEGER, org_net_value DOUBLE, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, ticker, range_days)
);
CREATE TABLE IF NOT EXISTS ths_lhb_institution (
    session DATE, thscode VARCHAR, range_days INTEGER, start_date DATE, end_date DATE,
    org_buy_value DOUBLE, org_sell_value DOUBLE, org_net_value DOUBLE, org_net_rate DOUBLE,
    org_buy_num INTEGER, org_sell_num INTEGER, available_at TIMESTAMPTZ,
    PRIMARY KEY(session, thscode, range_days)
);
"""


class Incomplete(RuntimeError):
    """A feed is incomplete, ambiguous or has not yet published today's data."""


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def request(resource, **params):
    for attempt in range(4):
        try:
            response = read_api(resource, **params)
            return response["data"], now_utc()
        except HithinkAPIError as error:
            transient = (error.kind == "request_failed" or error.status == 429
                         or error.code in (4001, 5001, 5002, 5003))
            if not transient or attempt == 3:
                raise
            sleep(2 ** attempt)


def stock(row):
    symbol = row["thscode"]
    if not isinstance(symbol, str) or not re.fullmatch(r"[0-9]{6}\.(?:SZ|SH|BJ)", symbol):
        raise Incomplete("invalid_stock")
    return symbol


def numbers(row, fields):
    values = []
    for name in fields:
        value = row[name]
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
            raise Incomplete("invalid_number")
        values.append(value)
    return values


def selected_json(row, fields):
    selected = {field: row[field] for field in fields if field in row}
    encoded = json.dumps(selected, ensure_ascii=False, allow_nan=False)
    secret = os.getenv(KEY_ENV)
    if secret and secret in encoded:
        raise Incomplete("invalid_provider_payload")
    return encoded


def source_time(data, day, received):
    raw = data.get("timestamp")
    if type(raw) is not int:
        raise Incomplete("missing_source_time")
    stamp = pd.Timestamp(raw, unit="ms", tz="UTC")
    local = stamp.tz_convert(SHANGHAI)
    if (local.date() != day or received.tz_convert(SHANGHAI).date() != day
            or local.time() < time(15) or stamp > received + pd.Timedelta(seconds=60)):
        raise Incomplete("unconfirmed_close")
    return stamp


def save(db, table, rows):
    if not rows:
        return
    # Only validated scalar fields reach the database. Preserve first-seen times on retries.
    batch_frame = pd.DataFrame(rows)
    db.execute(f"INSERT INTO {table} SELECT * FROM batch_frame ON CONFLICT DO NOTHING")


def universe(db, day):
    cached = db.execute("SELECT thscode FROM ths_universe WHERE session=? ORDER BY thscode", [day]).fetchall()
    if cached:
        return [row[0] for row in cached]
    stocks = set()
    while True:
        data, received = request("tickers", asset_type="a-share", limit=10000, offset=len(stocks))
        rows = items(data, "item")
        codes = {stock(row) for row in rows}
        if len(codes) != len(rows) or stocks.intersection(codes):
            raise Incomplete("duplicate_ticker")
        stocks.update(codes)
        if len(rows) < 10000:
            break
    if not stocks or received.tz_convert(SHANGHAI).date() != day:
        raise Incomplete("no_current_universe")
    save(db, "ths_universe", [(day, s, received) for s in sorted(stocks)])
    return sorted(stocks)


def valuations(db, day):
    symbols = universe(db, day)
    known = {r[0] for r in db.execute("SELECT thscode FROM ths_valuations WHERE session=?", [day]).fetchall()}
    missing = [symbol for symbol in symbols if symbol not in known]
    for start in range(0, len(missing), 100):
        chunk = missing[start:start + 100]
        data, received = request(VALUATION, thscodes=",".join(chunk))
        stamp = source_time(data, day, received)
        rows = items(data, "item")
        codes = {stock(row) for row in rows}
        if data.get("total") != len(rows) or len(codes) != len(rows) or not codes.issubset(chunk):
            raise Incomplete("invalid_valuation_batch")
        save(db, "ths_valuations", [(day, stock(r), *numbers(r, METRICS), stamp, max(stamp, received)) for r in rows])
        known.update(codes)
    return len(symbols), len(known)


def pool_snapshot(db, day, resource):
    date_ms = pd.Timestamp(day, tz=SHANGHAI).value // 1_000_000
    page, expected = 1, None
    records, details = {}, []
    while True:
        data, received = request(resource, date_ms=date_ms, page=page, size=200)
        stamp = source_time(data, day, received)
        pagination = data["pagination"]
        total = pagination["total"]
        if (type(total) is not int or total < 0 or pagination["page"] != page or pagination["size"] != 200
                or pagination["pages"] != math.ceil(total / 200) or (expected is not None and expected != total)):
            raise Incomplete("unstable_pagination")
        expected = total
        for row in items(data, "item"):
            symbol = stock(row)
            if symbol in records:
                raise Incomplete("duplicate_stock")
            records[symbol] = (day, resource, symbol, stamp, max(stamp, received))
            details.append((day, resource, symbol, selected_json(row, POOL_FIELDS), max(stamp, received)))
        if page >= pagination["pages"]:
            break
        page += 1
    if not records or len(records) != expected:
        raise Incomplete("empty_or_incomplete_pool")
    db.execute("BEGIN")
    try:
        save(db, "ths_limit_pools", list(records.values()))
        save(db, "ths_limit_details", details)
        db.execute("COMMIT")
    except Exception:
        db.execute("ROLLBACK")
        raise
    return expected, len(records)


def institutions(db, day):
    data, received = request(MARKET_LHB, date=day.isoformat(), board_type="org")
    if data["trade_date"] != day.isoformat() or data["board_type"] != "org":
        raise Incomplete("wrong_board_date")
    board = items(data, "stock_items")
    targets = set()
    unresolved = {}
    for row in board:
        if row.get("thscode"):
            code = stock(row)
        else:
            ticker = row.get("ticker")
            if not isinstance(ticker, str) or not re.fullmatch(r"[0-9]{6}", ticker):
                raise Incomplete("missing_ticker")
            matches = [s for s in universe(db, day) if s[:6] == ticker]
            if len(matches) != 1:
                unresolved[ticker, row["range_days"]] = numbers(row, ["org_net_value"])[0]
                continue
            code = matches[0]
        targets.add((code, row["range_days"]))
    count = len(targets) + len(unresolved)
    unique = len({s for s, _ in targets}) + len({s for s, _ in unresolved})
    if (not targets or len(board) != data["count"] or count != len(board)
            or data["stock_count"] != unique or any(n not in (1, 3) for _, n in targets)):
        raise Incomplete("board_not_ready")
    save(db, "ths_lhb_board", [(day, s, n, received) for s, n in sorted(targets)])
    if unresolved:
        save(db, "ths_lhb_unmapped", [(day, s, n, amount, received) for (s, n), amount in unresolved.items()])
        print(f"{day} A 股目录外或代码有歧义的机构榜记录另存 {len(unresolved)} 条。")
    # The provider can publish more stocks later in the evening. Never discard earlier observations.
    targets = set(db.execute("SELECT thscode, range_days FROM ths_lhb_board WHERE session=?", [day]).fetchall())
    known = set(db.execute("""
        SELECT thscode, range_days FROM ths_lhb_institution
        JOIN ths_lhb_departments USING (session, thscode, range_days) WHERE session=?
    """, [day]).fetchall())
    for code in sorted({s for s, _ in targets - known}):
        try:
            detail, seen = request(STOCK_LHB, date=day.isoformat(), thscode=code)
        except HithinkAPIError as exc:
            if exc.code == 3002:
                continue
            raise
        if detail["trade_date"] != day.isoformat() or detail["thscode"] != code:
            raise Incomplete("wrong_detail")
        records, departments = {}, []
        for row in items(detail, "item"):
            n = row["range_days"]
            first = date.fromisoformat(row["start_date"])
            if n not in (1, 3) or n in records or row["end_date"] != day.isoformat() or first > day or (n == 1 and first != day):
                raise Incomplete("invalid_institution_window")
            if (code, n) in targets:
                records[n] = (day, code, n, first, day, *numbers(row, ORG), seen)
                seats = selected_json(row, ("buy_departments", "sell_departments"))
                departments.append((day, code, n, seats, seen))
        save(db, "ths_lhb_institution", list(records.values()))
        save(db, "ths_lhb_departments", departments)
        known.update((code, n) for n in records)
    return len(targets), len(known.intersection(targets))


def collect(db, day, resources=(*POOL_RESOURCES, MARKET_LHB, VALUATION)):
    db.execute(SCHEMA)
    complete = True
    for resource in resources:
        previous = db.execute("SELECT state FROM ths_runs WHERE session=? AND resource=?", [day, resource]).fetchone()
        if previous == ("complete",):
            if resource == VALUATION:
                continue
            if resource in POOL_RESOURCES and db.execute(
                    "SELECT count(*) FROM ths_limit_details WHERE session=? AND pool=?", [day, resource]).fetchone()[0]:
                continue
        expected = received = None
        try:
            if resource == VALUATION:
                expected, received = valuations(db, day)
            elif resource == MARKET_LHB:
                expected, received = institutions(db, day)
            else:
                expected, received = pool_snapshot(db, day, resource)
            state = "complete" if expected == received else "partial"
        except HithinkAPIError as exc:
            state = f"{exc.kind}_{exc.status}_{exc.code}"
        except Incomplete as exc:
            state = str(exc)
        except (KeyError, TypeError, ValueError, OverflowError):
            state = "schema_error"
        if state != "complete":
            complete = False
        if previous != ("complete",) or expected is not None:
            db.execute("INSERT OR REPLACE INTO ths_runs VALUES (?, ?, ?, ?, ?, ?)",
                       [day, resource, state, expected, received, now_utc()])
        print(day, resource, state, f"{received}/{expected}" if expected is not None else "", flush=True)
    return complete


def retry_boards(db, day):
    """Recheck early lists and missing board details using the original session, with today's receipt time."""
    pending = db.execute("""
        SELECT session FROM ths_runs
        WHERE resource=? AND session < ? AND session >= ? - INTERVAL 1 YEAR
          AND (state <> 'complete' OR CAST(timezone('Asia/Shanghai', checked_at) AS DATE) = session)
        ORDER BY session DESC LIMIT 5
    """, [MARKET_LHB, day, day]).fetchall()
    success = True
    for (prior,) in pending:
        if not collect(db, prior, (MARKET_LHB,)):
            success = False
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    args = parser.parse_args()
    now = now_utc().tz_convert(SHANGHAI)
    if now.weekday() >= 5:
        print("周末休市，跳过采集。")
        return
    if now.time() < time(15, 15):
        parser.error("请在北京时间 15:15 后采集收盘数据")
    if not os.getenv(KEY_ENV):
        parser.error(f"当前进程缺少 {KEY_ENV}")
    try:
        calendar, received = request("trading_days")
        dates = [date.fromisoformat(row["date"]) for row in items(calendar, "item")]
    except HithinkAPIError as error:
        parser.error(f"交易日历请求失败 {error.kind} HTTP={error.status} code={error.code}")
    except (ValueError, TypeError, KeyError):
        parser.error("交易日历格式异常")
    if not dates or max(dates) > now.date() or received.tz_convert(SHANGHAI).date() != now.date():
        parser.error("交易日历异常")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(args.db)) as db:
        db.execute(SCHEMA)
        db.execute("INSERT OR REPLACE INTO ths_calendar_checks VALUES (?, ?, ?)", [now.date(), max(dates), received])
        if now.date() not in dates:
            print("同花顺交易日历未列出今日，跳过采集。")
            return
        success = collect(db, now.date())
        success = retry_boards(db, now.date()) and success
    if not success:
        parser.exit(1, "部分数据缺失或尚未发布，已保存可核验记录。可在当日晚些时候重跑补采。\n")
    print(f"已保存 {args.db}")


if __name__ == "__main__":
    main()
