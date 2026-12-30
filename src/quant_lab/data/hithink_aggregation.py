"""Build ETF point-in-time features from verified constituent and HiThink exports."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.data.hithink_features import CLOSE_OFFSET, SHANGHAI, utc_timestamps
from quant_lab.data.store import MarketStore

ETF_DAY = ["session", "symbol"]
STOCK_DAY = ["session", "thscode"]
PIT_COLUMNS = ["symbol", "factor", "value", "observed_at", "available_at"]
LIMIT_FLAGS = ["limit_up", "limit_break", "limit_down"]


def daily_table(frame: pd.DataFrame, keys: list[str], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    frame = frame.copy()
    date = pd.DatetimeIndex(pd.to_datetime(frame["session"], errors="raise"))
    if date.tz is not None:
        if str(date.tz) not in {"UTC", SHANGHAI}:
            raise ValueError("session labels must be date-only, UTC midnight or Shanghai midnight")
        date = date.tz_localize(None)
    if not date.equals(date.normalize()):
        raise ValueError("session must denote a Shanghai trading date")
    frame["session"] = date.tz_localize("UTC").as_unit("ns")
    if not frame["session"].isin(sessions).all() or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Unknown session, missing identifier or duplicate in {keys}")
    return frame


def optional_utc(values: pd.Series, field: str) -> pd.Series:
    present = values.notna()
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    if present.any():
        result.loc[present] = utc_timestamps(values.loc[present], field)
    return result


def stock_roe_at_close(members: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Select the latest known fiscal period and the then-known same quarter one year prior."""
    filings = filings[["thscode", "report", "roe_pct", "available_at"]].copy()
    if filings["thscode"].isna().any() or not filings["report"].astype(str).str.fullmatch(r"\d{4}-[1-4]").all():
        raise ValueError("ROE filings require a stock and YYYY-Q report")
    filings["quarter"] = pd.PeriodIndex(filings["report"].str.replace("-", "Q"), freq="Q")
    filings["available_at"] = utc_timestamps(filings["available_at"], "filing available_at")
    filings["roe_pct"] = pd.to_numeric(filings["roe_pct"], errors="raise")
    quarter_end = filings["quarter"].dt.end_time.dt.normalize().dt.tz_localize(SHANGHAI).dt.tz_convert("UTC")
    if filings["available_at"].lt(quarter_end).any() or filings.duplicated(["thscode", "quarter", "available_at"]).any():
        raise ValueError("ROE filing versions must be unique and dated on or after their period end")
    filings = filings.sort_values(["thscode", "available_at", "quarter"])
    states = []
    for stock, history in filings.groupby("thscode", sort=False):
        known = {}
        for released_at, updates in history.groupby("available_at", sort=False):
            known.update(zip(updates["quarter"], updates["roe_pct"]))
            latest = max(known)
            prior_roe = known.get(latest - 4, np.nan)
            expiry = latest.end_time.normalize().tz_localize(SHANGHAI).tz_convert("UTC") + pd.Timedelta(days=270)
            states.append((stock, released_at, expiry, known[latest] - prior_roe))
    left = members[STOCK_DAY].drop_duplicates().assign(close=lambda f: f["session"] + CLOSE_OFFSET)
    if not states:
        return left.assign(roe_yoy=np.nan, roe_available_at=pd.Series(pd.NaT, dtype="datetime64[ns, UTC]"))
    right = pd.DataFrame(states, columns=["thscode", "roe_available_at", "expiry", "roe_yoy"])
    right["roe_available_at"] = right["roe_available_at"].astype("datetime64[ns, UTC]")
    matched = pd.merge_asof(left.sort_values("close"), right.sort_values("roe_available_at"),
                            left_on="close", right_on="roe_available_at", by="thscode")
    matched["roe_yoy"] = matched["roe_yoy"].where(matched["close"].le(matched["expiry"]) & np.isfinite(matched["roe_yoy"]))
    return matched[[*STOCK_DAY, "roe_yoy", "roe_available_at"]]


def rolling_last_release(times: pd.Series, window: int) -> pd.Series:
    data = pd.DatetimeIndex(times).as_unit("ns").asi8
    result = np.full(len(data), pd.NaT.value, dtype=np.int64)
    if len(data) >= window:
        windows = np.lib.stride_tricks.sliding_window_view(data, window)
        result[window - 1:] = np.where((windows == pd.NaT.value).any(axis=1), pd.NaT.value, windows.max(axis=1))
    return pd.Series(pd.to_datetime(result, utc=True, unit="ns"), index=times.index)


def build_features(members: pd.DataFrame, baskets: pd.DataFrame, sessions: pd.DatetimeIndex,
                   stocks: pd.DataFrame | None = None, filings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate only complete eligible baskets, retaining the last component's release time."""
    members = daily_table(members[[*ETF_DAY, "thscode"]], [*ETF_DAY, "thscode"], sessions)
    baskets = daily_table(baskets[[*ETF_DAY, "member_count", "available_at"]], ETF_DAY, sessions)
    baskets["basket_ready"] = utc_timestamps(baskets["available_at"], "basket available_at")
    actual = members.groupby(ETF_DAY).size().rename("count").reset_index()
    counts = baskets.merge(actual, on=ETF_DAY, how="outer", validate="one_to_one")
    if counts.empty or not (counts["member_count"].eq(counts["count"]) & counts["count"].gt(0)).all():
        raise ValueError("Constituent rows do not match the independently verified basket counts")
    combined = members.merge(baskets[[*ETF_DAY, "basket_ready"]], on=ETF_DAY, validate="many_to_one")
    if stocks is not None:
        combined = combined.merge(daily_table(stocks, STOCK_DAY, sessions), on=STOCK_DAY, how="left",
                                  validate="many_to_one")
    if filings is not None:
        combined = combined.merge(stock_roe_at_close(members, filings), on=STOCK_DAY, how="left",
                                  validate="many_to_one")
    combined["close"] = combined["session"] + CLOSE_OFFSET
    output = []

    def aggregate(columns, release, operations, *, after_close=False):
        time = optional_utc(combined[release], release)
        if after_close and (time.notna() & time.le(combined["close"])).any():
            raise ValueError(f"{release} must confirm completed data after the trading close")
        values = combined[columns].apply(pd.to_numeric, errors="raise")
        complete = np.isfinite(values).all(axis=1) & time.notna()
        ready = pd.concat([time, combined["basket_ready"], combined["close"]], axis=1).max(axis=1)
        block = combined[ETF_DAY].join(values).assign(ready=ready, complete=complete)
        group = block.groupby(ETF_DAY)
        daily = group.agg({**operations, "ready": "max", "complete": "all"})
        return daily.drop(columns="complete").where(daily["complete"], axis=0)

    def emit(daily, factor):
        frame = daily.dropna(subset=["value", "ready"]).reset_index()
        frame["factor"] = factor
        frame["observed_at"] = frame["session"] + CLOSE_OFFSET
        frame["available_at"] = frame.pop("ready")
        output.append(frame[PIT_COLUMNS])

    def rolling(daily, window, statistic, factor):
        for symbol, frame in daily.groupby(level="symbol", sort=False):
            series = frame.droplevel("symbol").reindex(sessions)
            result = pd.DataFrame({"value": statistic(series), "ready": rolling_last_release(series["ready"], window)},
                                  index=sessions)
            result.index.name = "session"
            emit(result.set_index(pd.Index([symbol] * len(result), name="symbol"), append=True), factor)

    if set([*LIMIT_FLAGS, "pool_available_at"]).issubset(combined.columns):
        flags = combined[LIMIT_FLAGS]
        if (flags.notna() & ~flags.isin([0, 1])).any().any():
            raise ValueError("Pool flags must be explicit 0/1 from all three completed lists")
        daily = aggregate(LIMIT_FLAGS, "pool_available_at", dict.fromkeys(LIMIT_FLAGS, "mean"), after_close=True)
        daily["value"] = daily["limit_up"] - daily["limit_break"] - daily["limit_down"]
        emit(daily, "limit_net_strength")
    if {"org_net_cny", "turnover_cny", "lhb_available_at"}.issubset(combined.columns):
        if combined["turnover_cny"].lt(0).any():
            raise ValueError("Industry turnover must be non-negative")
        daily = aggregate(["org_net_cny", "turnover_cny"], "lhb_available_at",
                          {"org_net_cny": "sum", "turnover_cny": "sum"}, after_close=True)
        rolling(daily, 20, lambda d: d["org_net_cny"].rolling(20).sum().div(
            d["turnover_cny"].rolling(20).sum().where(lambda value: value > 0)), "inst_lhb_net")
    if {"pb_mrq", "pb_available_at"}.issubset(combined.columns):
        too_early = optional_utc(combined["pb_available_at"], "pb_available_at").lt(combined["close"])
        if too_early.any():
            raise ValueError("PB closing snapshots must be available at or after close")
        combined["pb_mrq"] = combined["pb_mrq"].where(combined["pb_mrq"].gt(0))
        daily = aggregate(["pb_mrq"], "pb_available_at", {"pb_mrq": "median"})
        rolling(daily, 252, lambda d: d["pb_mrq"].rolling(252).rank(pct=True), "valuation_percentile")
    if filings is not None:
        daily = aggregate(["roe_yoy"], "roe_available_at", {"roe_yoy": "median"}).rename(columns={"roe_yoy": "value"})
        emit(daily, "roe_yoy")
    if not output or all(frame.empty for frame in output):
        raise ValueError("No complete point-in-time ETF factor observations")
    result = pd.concat([frame for frame in output if not frame.empty], ignore_index=True)
    return result.sort_values("observed_at").drop_duplicates(["symbol", "factor", "available_at"], keep="last")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, required=True, help="Historically eligible constituents")
    parser.add_argument("--baskets", type=Path, required=True, help="Independently verified member counts and timestamps")
    parser.add_argument("--stocks", type=Path, help="Audited daily stock observations")
    parser.add_argument("--filings", type=Path, help="Audited ROE values by report and actual publication timestamp")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    store = MarketStore()
    try:
        sessions = store.load_etf("510300").index.normalize().unique().sort_values().as_unit("ns")
    finally:
        store.close()
    result = build_features(pd.read_parquet(args.members), pd.read_parquet(args.baskets), sessions,
                            pd.read_parquet(args.stocks) if args.stocks else None,
                            pd.read_parquet(args.filings) if args.filings else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(result.groupby("factor")["observed_at"].agg(["size", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
