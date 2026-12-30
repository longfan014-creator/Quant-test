"""Measure date coverage of allowlisted HiThink public A-share endpoints."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from datetime import date
import math
import os
from pathlib import Path
import time

import pandas as pd

from quant_lab.config import REPORTS_DIR
from quant_lab.data.hithink_features import (
    ENDPOINTS, KEY_ENV, POOL_RESOURCES, SHANGHAI, HithinkAPIError, read_api,
)
from quant_lab.data.store import MarketStore

MARKET_LHB = "dragon-tiger-list"
STOCK_LHB = "dragon-tiger-stock-institution"
VALUATION = "valuation_snapshot"
FINANCIAL = "financial_indicators"
RESOURCES = (*POOL_RESOURCES, MARKET_LHB, STOCK_LHB, VALUATION, FINANCIAL)
IS_START, OOS_START = "2021-01-27", "2024-07-01"
OOS_END = "2026-12-09"
DOCS = "https://github.com/Hithink-Tech-Org/Financial-API/blob/main/docs/api/a-share/"
INDUSTRY_DOC = "https://github.com/Hithink-Tech-Org/Financial-API/blob/main/examples/inspirations/09-industry-strength-rotation/README.md"
BOUNDS = {
    **dict.fromkeys(POOL_RESOURCES, "可传交易日，公开文档未承诺历史深度"),
    MARKET_LHB: "公开文档限定最近一年",
    STOCK_LHB: "公开文档限定最近一年；只计单日机构记录",
    VALUATION: "仅当前快照，须从实盘观测日起积累",
    FINANCIAL: "可按报告期查询，指标响应无财报披露时间或版本历史",
}
DOCUMENTED_FIELDS = {
    **dict.fromkeys(POOL_RESOURCES, "`timestamp`, `pagination`, `item[].thscode`"),
    MARKET_LHB: "`trade_date`, `timestamp`, `stock_items[].thscode`, `range_days`",
    STOCK_LHB: "`trade_date`, `start_date`, `end_date`, `org_net_value`",
    VALUATION: "`timestamp`, `item[].thscode`, `pb_mrq`",
    FINANCIAL: "`report`, `indicators[].index_id`, `value`",
}


@dataclass
class Probe:
    endpoint: str
    requested: str
    outcome: str
    http: int | None = None
    code: int | None = None
    verified_period: str = ""
    fields: str = ""


def observed_fields(data: dict, groups: dict[str, list[dict]]) -> str:
    """Record field names only, including fixed numeric response envelope metadata separately."""
    secret = os.getenv(KEY_ENV)
    paths = list(data)
    for prefix, entries in groups.items():
        paths.extend(f"{prefix}.{key}" for entry in entries for key in entry)
    return ", ".join(sorted({name for name in paths if name.isascii()
                             and all(c.isalnum() or c in "_." for c in name)
                             and (not secret or secret not in name)}))


def items(data: dict, key: str) -> list[dict]:
    value = data.get(key)
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError("invalid array")
    return value


def numeric(value) -> bool:
    try:
        return type(value) is not bool and math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False


def summarize(resource: str, requested: str, data: dict, thscode: str):
    """Validate response identity before treating nonempty samples as coverage evidence."""
    if resource == FINANCIAL:
        indicators = [row for ability in items(data, "abilities") for row in items(ability, "indicators")]
        names = observed_fields(data, {"abilities": data["abilities"], "indicators": indicators})
        if data.get("thscode") != thscode or data.get("report") != requested:
            return "response_period_mismatch", "", names, []
        found = any(row.get("index_id") == "index_weighted_avg_roe" and numeric(row.get("value"))
                    for row in indicators)
        return ("verified_report_value" if found else "no_report_value",
                requested if found else "", names, [])
    key = "stock_items" if resource == MARKET_LHB else "item"
    rows = items(data, key)
    page = data.get("pagination", {})
    if not isinstance(page, dict):
        raise ValueError("invalid pagination")
    names = observed_fields(data, {key: rows, "pagination": [page]})
    if resource == VALUATION:
        usable = any(row.get("thscode") == thscode and numeric(row.get("pb_mrq")) for row in rows)
        return "current_snapshot" if usable else "no_snapshot_value", "", names, []
    if resource in POOL_RESOURCES:
        raw_time = data.get("timestamp")
        ready_day = pd.to_datetime(raw_time, unit="ms", utc=True, errors="coerce")
        if pd.isna(ready_day):
            return "no_date_evidence", "", names, []
        if ready_day.tz_convert(SHANGHAI).date().isoformat() != requested:
            return "response_period_mismatch", "", names, []
        if page.get("page") != 1 or type(page.get("total")) is not int or page["total"] < len(rows):
            return "invalid_pagination", "", names, []
        usable = any(isinstance(row.get("thscode"), str) for row in rows)
    elif resource == MARKET_LHB:
        if data.get("trade_date") != requested or data.get("board_type") != "org":
            return "response_period_mismatch", "", names, []
        candidates = [row["thscode"] for row in rows if row.get("range_days") == 1
                      and isinstance(row.get("thscode"), str)
                      and len(row["thscode"]) == 9 and row["thscode"][:6].isdigit()
                      and row["thscode"][6:] in {".SH", ".SZ", ".BJ"}]
        usable = bool(candidates)
        return ("verified_sample" if usable else "no_single_day_stock",
                requested if usable else "", names, candidates)
    else:
        if data.get("thscode") != thscode or data.get("trade_date") != requested:
            return "response_period_mismatch", "", names, []
        usable = any(row.get("range_days") == 1 and row.get("start_date") == requested
                     and row.get("end_date") == requested and numeric(row.get("org_net_value"))
                     for row in rows)
    return "verified_sample" if usable else "empty_or_unverified_value", requested if usable else "", names, []


def probe_resources(days: list[str], reports: list[str], pause: float) -> list[Probe]:
    results = []
    unavailable = set()
    stopped = False

    def fetch(resource, period, matched_stock="", **params):
        nonlocal stopped
        if stopped or resource in unavailable:
            results.append(Probe(resource, period, "skipped_after_provider_error"))
            return []
        if results:
            time.sleep(pause)
        try:
            data = read_api(resource, **params)["data"]
            outcome, verified, names, matching = summarize(resource, period, data, matched_stock)
        except HithinkAPIError as exc:
            results.append(Probe(resource, period, exc.kind, exc.status, exc.code))
            if exc.status == 429 or exc.code in {2001, 4001} or exc.kind == "request_failed":
                stopped = True
            elif exc.status in {401, 403} or exc.code in {2003, 2004}:
                unavailable.add(resource)
            return []
        except (ValueError, TypeError, OverflowError):
            results.append(Probe(resource, period, "unrecognized_schema", 200, 0))
            return []
        results.append(Probe(resource, period, outcome, 200, 0, verified, names))
        return matching

    stock, pb_stock = "300033.SZ", "600519.SH"
    fetch(VALUATION, "snapshot", pb_stock, thscodes=pb_stock)
    for report in reports:
        fetch(FINANCIAL, report, stock, thscode=stock, report=report)
    for session in days:
        date_ms = pd.Timestamp(session, tz=SHANGHAI).value // 1_000_000
        for pool in POOL_RESOURCES:
            fetch(pool, session, date_ms=date_ms, page=1, size=50)
        candidates = fetch(MARKET_LHB, session, board_type="org", date=session)
        for candidate in dict.fromkeys(candidates[:3] or [stock]):
            fetch(STOCK_LHB, session, candidate, thscode=candidate, date=session, range_days=1)
            if results[-1].verified_period or results[-1].outcome in {"provider_error", "skipped_after_provider_error"}:
                break
    return results


def report(folder: Path, results: list[Probe], sessions: list[str]):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "endpoint_probes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, [field.name for field in fields(Probe)])
        writer.writeheader()
        writer.writerows(map(asdict, results))
    lines = [
        "# 同花顺接口历史深度与字段实测表", "",
        "当前 Codex 进程未读取到 `HITHINK_FINANCE_API_KEY`，本次未发送账号请求。"
        if not results else "已执行公开接口探测。每条请求的状态、已验证期间、返回字段名见 CSV。",
        "",
        "| 公开接口 | 文档边界及关键字段 | 实际状态 | 最早和最晚已证实的样本 | IS / OOS 已验证交易日 | 回测准入 |",
        "|---|---|---|---|---|---|",
    ]
    for resource in RESOURCES:
        rows = [row for row in results if row.endpoint == resource]
        confirmed = sorted({row.verified_period for row in rows if row.verified_period})
        outcomes = sorted({row.outcome for row in rows})
        errors = sorted({str(row.code) if row.code else f"HTTP {row.http}" for row in rows if row.outcome == "provider_error"})
        permission = "已有成功响应" if any(row.http == 200 and row.code == 0 for row in rows) else "尚未验证"
        if any(row.code == 2004 for row in rows):
            permission = "未获授权"
        status = f"{permission}。{', '.join(outcomes)}" if outcomes else "未实测"
        if errors:
            status += f"（{', '.join(errors)}）"
        is_count = sum(IS_START <= period < OOS_START for period in confirmed)
        oos_count = sum(OOS_START <= period <= OOS_END for period in confirmed)
        if resource in {VALUATION, FINANCIAL} or not outcomes:
            counts = "—"
        else:
            counts = f"{is_count} / {oos_count}"
        eligibility = {
            VALUATION: "仅可从实测快照起积累",
            MARKET_LHB: "公开窗口不足以覆盖冻结 IS",
            STOCK_LHB: "公开窗口不足以覆盖冻结 IS",
        }.get(resource, "待完成历史与可用时点审计")
        lines.append(f"| `{ENDPOINTS[resource]}` | {BOUNDS[resource]}。{DOCUMENTED_FIELDS[resource]} | "
                     f"{status} | "
                     f"{' 至 '.join((confirmed[0], confirmed[-1])) if confirmed else '—'} | "
                     f"{counts} | {eligibility} |")
    lines.extend((
        "", f"本次选择了 {len(sessions)} 个本地交易日。日期探测以返回同日数据和存在可用记录为证；"
        "空榜、超权限或未返回当日数据不会计为历史覆盖。最早查询命中不代表服务边界，"
        "零散命中不代表连续覆盖。财务探测以单只股票的返回值核对报告期。"
        "估值的最大上游时间不会视为每只股票的发布时间。",
        "",
        "response_period_mismatch 表示响应时点或交易日与请求不符。三池的 timestamp 表示数据就绪时间，"
        "历史请求出现此状态时，无法仅凭该时间验证数据所属日期。1002 表示参数格式无效，1003 表示参数超出范围。"
        "逐次响应字段和错误码见 [请求明细](endpoint_probes.csv)。",
        "",
        "真实回测还需完整的历史行业成分、成交额、全部榜单分页及逐条可用时点。"
        "同花顺官方行业案例说明成分接口提供当前截面，历史 ETF 对应指数的有效成分需另行取得。"
        "财务指标需匹配实际披露时间和当时版本。回测命令会在模型训练前检查日期及 ETF 覆盖。",
        "",
        f"[公开接口目录]({DOCS}README.md) · [涨跌停池]({DOCS}limit-up-data.md) · "
        f"[龙虎榜机构详情]({DOCS}special-data-dragon-tiger-stock-institution.md) · "
        f"[估值快照]({DOCS}valuations-snapshot.md) · [财务指标]({DOCS}financials-indicators.md) · "
        f"[行业成分覆盖说明]({INDUSTRY_DOC})",
    ))
    path = folder / "同花顺接口历史深度与字段实测表.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sample_sessions(start: date | None, end: date | None) -> list[str]:
    store = MarketStore()
    try:
        calendar = sorted(set(store.load_etf("510300").index.strftime("%Y-%m-%d")))
    finally:
        store.close()
    if start is not None and end is not None:
        return [day for day in calendar if start.isoformat() <= day <= end.isoformat()][::-1]
    current = pd.Timestamp(calendar[-1])
    anchors = (current, pd.Timestamp(calendar[-2]), current - pd.Timedelta(days=90), current - pd.Timedelta(days=365),
               pd.Timestamp(OOS_START), pd.Timestamp("2023-01-03"),
               pd.Timestamp(IS_START), pd.Timestamp("2019-03-01"))
    return sorted({available[-1] for anchor in anchors
                   if (available := [day for day in calendar if day <= anchor.date().isoformat()])}, reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, help="First local trading date to probe")
    parser.add_argument("--end", type=date.fromisoformat, help="Last local trading date to probe")
    parser.add_argument("--pause", type=float, default=.5, help="Seconds between HTTP calls")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "hithink")
    args = parser.parse_args()
    if (args.start is None) != (args.end is None) or (args.start and args.start > args.end):
        parser.error("provide both --start and --end in ascending order")
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error("--pause must be finite and non-negative")
    if not os.getenv(KEY_ENV):
        # Preserve earlier live evidence when a later process starts without credentials.
        evidence = args.output / "endpoint_probes.csv"
        destination = args.output / "missing_credentials" if evidence.exists() and len(
            evidence.read_text(encoding="utf-8-sig").splitlines()) > 1 else args.output
        print(report(destination, [], []))
        raise SystemExit(2)
    days = sample_sessions(args.start, args.end)
    if not days:
        parser.error("no local market sessions in the requested interval")
    reports = ["2026-3", "2025-4", "2024-2", "2021-1", "2020-1", "2018-4"]
    results = probe_resources(days, reports, args.pause)
    print(report(args.output, results, days))
    if not any(row.code == 0 for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
