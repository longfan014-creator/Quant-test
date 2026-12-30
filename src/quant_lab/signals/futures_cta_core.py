"""Causal continuous trend forecasts and position targets for USD-M futures."""

from __future__ import annotations

from collections.abc import Mapping
from collections import deque
from dataclasses import dataclass
from math import isfinite
from types import SimpleNamespace

import numpy as np
import pandas as pd

BARS_PER_DAY = 6
VOL_BARS = 20 * BARS_PER_DAY
FORECAST_SCALE = 10
FORECAST_CAP = 20


@dataclass(frozen=True)
class TrendParameters:
    entry_lookback: int = 42
    exit_lookback: int = 20
    ema_period: int = 120
    atr_period: int = 20
    stop_atr_mult: float = 3.0


BASE_TREND = TrendParameters()


def binary_entry_side(close, ema, entry_high, entry_low, atr):
    valid = np.isfinite(ema) & (atr > 0)
    buy = valid & (close > ema) & (close > entry_high)
    sell = valid & (close < ema) & (close < entry_low)
    if np.isscalar(close):
        return int(buy) - int(sell)
    return np.select([buy, sell], [1, -1], default=0)


def binary_target_notional(cash, prev_close, atr, stop_multiple):
    return min(cash * 0.96, cash * 0.045 * prev_close / (stop_multiple * atr))


class BinaryForecast:
    """Incremental Donchian, EMA and ATR as observed immediately before a new bar opens."""

    def __init__(self, trend=BASE_TREND, saved=None):
        self.trend = trend
        saved = saved or {}
        n = max(trend.entry_lookback, trend.exit_lookback) + 1
        self.high = deque(saved.get("high", ()), maxlen=n)
        self.low = deque(saved.get("low", ()), maxlen=n)
        self.ranges = deque(saved.get("ranges", ()), maxlen=trend.atr_period)
        self.count = saved.get("count", 0)
        self.ema = saved.get("ema")
        self.close = saved.get("close")

    def observe(self, h, l, c):
        prev = self.close if self.close is not None else c
        self.ranges.append(max(h - l, abs(h - prev), abs(l - prev)))
        self.high.append(h)
        self.low.append(l)
        alpha = 2 / (self.trend.ema_period + 1)
        self.ema = c if self.ema is None else (1 - alpha) * self.ema + alpha * c
        self.close = c
        self.count += 1

    def before_open(self):
        trend = self.trend
        nan = float("nan")
        highs, lows = list(self.high), list(self.low)
        atr = sum(self.ranges) / trend.atr_period if len(self.ranges) == trend.atr_period else nan
        entry_high = max(highs[-trend.entry_lookback - 1:-1]) if len(highs) > trend.entry_lookback else nan
        entry_low = min(lows[-trend.entry_lookback - 1:-1]) if len(lows) > trend.entry_lookback else nan
        close = self.close if self.close is not None else nan
        ema = self.ema if self.count >= trend.ema_period else nan
        side = binary_entry_side(close, ema, entry_high, entry_low, atr)
        return SimpleNamespace(prev_close=close, prev_high=highs[-1] if highs else nan,
                               prev_low=lows[-1] if lows else nan, atr=atr, ema=ema, entry_side=side,
                               exit_high=max(highs[-trend.exit_lookback - 1:-1]) if len(highs) > trend.exit_lookback else nan,
                               exit_low=min(lows[-trend.exit_lookback - 1:-1]) if len(lows) > trend.exit_lookback else nan)

    def snapshot(self):
        return {"high": list(self.high), "low": list(self.low), "ranges": list(self.ranges),
                "count": self.count, "ema": self.ema, "close": self.close}


@dataclass(frozen=True)
class CarverParameters:
    fast_span: int = 16
    vol_target: float = 0.20
    inertia: float = 0.10


def ewmac_inputs(close: pd.Series, fast_span: int) -> tuple[pd.DataFrame, pd.Series]:
    """Return execution-time inputs using bars closed before the execution bar."""
    vol = close.pct_change(fill_method=None).rolling(VOL_BARS).std() * np.sqrt(365 * BARS_PER_DAY)
    unit_vol = (close * vol).where(vol > 0)
    raw = {}
    for scale, horizon in zip((1, 2, 4), ("short", "medium", "long")):
        fast = fast_span * scale
        slow = fast * 4
        fast_ema = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
        slow_ema = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
        raw[horizon] = (fast_ema - slow_ema) / unit_vol
    return pd.DataFrame(raw).shift(1), vol.shift(1).rename("annualized_vol")


def fit_scales(raw_by_symbol: Mapping[str, pd.DataFrame], split: pd.Timestamp) -> pd.Series:
    training = pd.concat([frame.loc[frame.index < split].dropna() for frame in raw_by_symbol.values()])
    mean_absolute = training.abs().mean()
    if training.empty or not np.isfinite(mean_absolute).all() or not mean_absolute.gt(0).all():
        raise ValueError("Insufficient pre-split observations to normalize forecasts")
    return (FORECAST_SCALE / mean_absolute).rename("scale")


def combine_forecast(raw: pd.DataFrame, scales: pd.Series) -> pd.Series:
    scaled = raw.mul(scales, axis="columns").clip(-FORECAST_CAP, FORECAST_CAP)
    return scaled.mean(axis=1, skipna=False).clip(-FORECAST_CAP, FORECAST_CAP).rename("forecast")


def target_position(
    equity: float, weight: float, vol_target: float, annualized_vol: float, forecast: float,
    price: float, hard_notional_cap: float,
) -> tuple[float, float]:
    """Return signed base units and maximum sleeve size for the inertia test."""
    if equity <= 0 or price <= 0 or annualized_vol <= 0 or not isfinite(annualized_vol + forecast):
        return 0.0, 0.0
    sleeve_equity = equity * weight
    max_notional = min(sleeve_equity * 0.96, hard_notional_cap)
    notional = sleeve_equity * (vol_target / annualized_vol) * (forecast / FORECAST_SCALE)
    return max(-max_notional, min(notional, max_notional)) / price, max_notional / price
