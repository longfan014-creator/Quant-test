"""Optional HiThink REST access and strictly as-of factor snapshots."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_lab.data.market_http import market_get

THS_ORIGIN = "https://fuyao.aicubes.cn"
KEY_ENV = "HITHINK_FINANCE_API_KEY"
SHANGHAI = "Asia/Shanghai"
CLOSE_OFFSET = pd.Timedelta(hours=7)
POOL_RESOURCES = ("limit-up-pool", "limit-break-pool", "limit-down-pool")
TARGET_FACTORS = {
    "limit_net_strength": ("ths_limit_net_strength", 1),
    "inst_lhb_net": ("ths_inst_lhb_net", 1),
    "valuation_percentile": ("ths_low_valuation_percentile", -1),
    "roe_yoy": ("ths_roe_yoy", 1),
}
ENDPOINTS = {
    "tickers": "/api/meta/tickers/list",
    "trading_days": "/api/a-share/calendar/trading-days",
    "index_history": "/api/a-share-index/prices/historical",
    "valuation_snapshot": "/api/a-share/valuations/snapshot",
    "financial_indicators": "/api/a-share/financials/indicators",
    **{name: f"/api/a-share/special-data/{name}"
       for name in (*POOL_RESOURCES, "dragon-tiger-list", "dragon-tiger-stock-institution")},
}
FEATURES = {"limit_up_share": ("ths_limit_up_share", 1),
            "net_inflow": ("ths_net_inflow", 1),
            **TARGET_FACTORS}


class HithinkAPIError(RuntimeError):
    """Carry only safe metadata, since a provider error could echo credentials."""

    def __init__(self, kind: str, status: int | None = None, code: int | None = None):
        super().__init__(kind)
        self.kind, self.status, self.code = kind, status, code


def read_api(resource: str, **params) -> dict:
    """Fetch a documented public capability if the account has permission."""
    if resource not in ENDPOINTS:
        raise HithinkAPIError("resource_not_allowlisted")
    key = os.getenv(KEY_ENV)
    if not key:
        raise HithinkAPIError("missing_environment_key")
    options = dict(params=params, headers={"X-api-key": key}, timeout=(4, 15), allow_redirects=False)
    url = THS_ORIGIN + ENDPOINTS[resource]
    try:
        response = market_get(url, **options)
    except (requests.RequestException, ValueError):
        raise HithinkAPIError("request_failed") from None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    code = payload.get("code") if isinstance(payload, dict) else None
    # Retain only recognized numeric status codes, even if a server echoes input in its error body.
    code = code if type(code) is int and (code == 0 or 1000 <= code < 6000) else None
    if response.status_code != 200 or code != 0:
        raise HithinkAPIError("provider_error", response.status_code, code)
    if not isinstance(payload.get("data"), dict):
        raise HithinkAPIError("invalid_data", response.status_code, code)
    return payload


def utc_timestamps(values: pd.Series, name: str) -> pd.DatetimeIndex:
    timestamps = pd.DatetimeIndex(values)
    if timestamps.tz is None or timestamps.hasnans:
        raise ValueError(f"{name} must contain timezone-aware timestamps")
    return timestamps.tz_convert("UTC").as_unit("ns")


def asof_feature_panels(path: Path, days: pd.DatetimeIndex, symbols) -> dict[str, pd.DataFrame]:
    """Load ETF-mapped history whose publication time was observable as of each close."""
    fields = ["symbol", "factor", "value", "observed_at", "available_at"]
    data = pd.read_parquet(path, columns=fields)
    if data.empty or not data["factor"].isin(FEATURES).all():
        raise ValueError("HiThink file must contain supported PIT factor rows")
    data["symbol"] = data["symbol"].astype(str)
    for name in ("observed_at", "available_at"):
        data[name] = utc_timestamps(data[name], name)
    if (data["observed_at"] > data["available_at"]).any() or data.duplicated(["symbol", "factor", "available_at"]).any():
        raise ValueError("Invalid HiThink publication ordering or duplicate versions")
    data["value"] = pd.to_numeric(data["value"], errors="raise")
    if not np.isfinite(data["value"]).all():
        raise ValueError("Invalid HiThink factor value")
    close = pd.DataFrame({"close_ts": (days + CLOSE_OFFSET).as_unit("ns")})
    output = {}
    for factor, frame in data.groupby("factor"):
        name, sign = FEATURES[factor]
        panels = {}
        for symbol in symbols:
            values = frame.loc[frame["symbol"].eq(symbol)].sort_values("available_at")
            if factor in TARGET_FACTORS:
                values = values.loc[values["observed_at"].eq(values["observed_at"].cummax())]
            match = pd.merge_asof(close, values, left_on="close_ts", right_on="available_at")
            if factor in TARGET_FACTORS:
                previous = close["close_ts"].shift().dt.normalize()
                previous = previous.fillna(close["close_ts"].dt.normalize())
                fresh = match["observed_at"].ge(previous)
            else:
                fresh = (match["close_ts"] - match["observed_at"]) <= pd.Timedelta(days=7)
            panels[symbol] = (match["value"].where(fresh).to_numpy() * sign)
        output[name] = pd.DataFrame(panels, index=days)
    return output
