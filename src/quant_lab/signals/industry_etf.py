"""Close-time industry breadth, complementary factors, and purged relative labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 10
BREADTH_LIMIT = .40


def macro_gate(industries: pd.DataFrame, broad: pd.Series) -> pd.DataFrame:
    ma = industries.rolling(60).mean()
    available = industries.notna() & ma.notna()
    coverage = available.sum(axis=1)
    breadth = (industries.gt(ma) & available).sum(axis=1) / coverage.where(coverage > 0)
    broad_ma = broad.rolling(60).mean()
    ready = breadth.notna() & broad_ma.notna() & broad.notna()
    risk_on = ready & ~(broad.lt(broad_ma) & breadth.lt(BREADTH_LIMIT))
    return pd.DataFrame({"available": coverage, "breadth": breadth, "broad_close": broad,
                         "broad_ma60": broad_ma, "risk_on": risk_on})


def industry_features(close: pd.DataFrame, amount: pd.DataFrame, broad: pd.Series) -> dict[str, pd.DataFrame]:
    daily = close.pct_change(fill_method=None)
    path = close.diff().abs().rolling(20).sum()
    # Signed directional efficiency in [-1, +1]: +1 smooth uptrend, -1 smooth downtrend
    efficiency = (close - close.shift(20)) / path.where(path > 0)
    log_volume_change = np.log(amount.where(amount > 0)).diff()
    participation = daily.rolling(20).corr(log_volume_change).clip(-1, 1)
    downside = -np.sqrt(daily.clip(upper=0).pow(2).rolling(20).mean() * 252)
    ex20 = close.pct_change(20, fill_method=None).sub(broad.pct_change(20, fill_method=None), axis=0)
    ex60 = close.pct_change(60, fill_method=None).sub(broad.pct_change(60, fill_method=None), axis=0)
    return {"path_efficiency_20": efficiency, "amount_price_confirmation_20": participation,
            "low_downside_volatility_20": downside, "relative_strength_acceleration": ex20 * (252 / 20) - ex60 * (252 / 60)}


def relative_panel(raw: dict[str, pd.DataFrame], opening: pd.DataFrame):
    # Eligibility is defined before any forward prices are examined.
    eligible = np.logical_and.reduce([np.isfinite(frame.to_numpy()) for frame in raw.values()])
    ranks = {name: frame.where(eligible).rank(axis=1, pct=True) for name, frame in raw.items()}
    features = pd.concat({name: frame.stack() for name, frame in ranks.items()}, axis=1).dropna()
    features.index.names = ["date", "symbol"]
    gross = (opening.shift(-(HORIZON + 1)) / opening.shift(-1) - 1).where(eligible)
    excess = gross.sub(gross.mean(axis=1), axis=0)
    dates = opening.index.to_series()
    feature_dates = features.index.get_level_values("date")
    features["gross"] = gross.stack().reindex(features.index)
    features["target"] = excess.stack().reindex(features.index)
    features["label_entry"] = dates.shift(-1).reindex(feature_dates).to_numpy()
    features["label_exit"] = dates.shift(-(HORIZON + 1)).reindex(feature_dates).to_numpy()
    return features.sort_index()
