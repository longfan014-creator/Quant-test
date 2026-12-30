"""Causal, unlevered risk controls for a two-sleeve NAV portfolio."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd

from quant_lab.comparison import BacktestResult
from quant_lab.runners.portfolio_lab import ALLOC_COST, LOOKBACK, target_weights

VOL_DAYS = 20
CORR_DAYS = 30
TARGET_VOL = .12
CORR_LIMIT = .50
SOFT_DD, HARD_DD = .08, .12


@dataclass(frozen=True)
class RiskLimits:
    volatility: bool = True
    drawdown: bool = True
    correlation: bool = True


@dataclass
class DrawdownThrottle:
    peak: float = 1.0
    stage: int = 0
    worst_loss: float = 0.0

    def update(self, equity: float) -> tuple[float, bool]:
        """Enter immediately on breach. Each half-recovery can release at most one step."""
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError("Portfolio equity must be finite and positive")
        self.peak = max(self.peak, equity)
        loss = 1 - equity / self.peak
        prior = self.stage
        required = 2 if loss >= HARD_DD - 1e-12 else int(loss >= SOFT_DD - 1e-12)
        self.worst_loss = max(self.worst_loss, loss)
        if required > self.stage:
            self.stage = required
        elif required < self.stage and loss <= self.worst_loss / 2 + 1e-12:
            self.stage -= 1
            self.worst_loss = loss
        if not self.stage:
            self.worst_loss = 0.0
        return (1., .5, .25)[self.stage], self.stage == 2 and prior != 2


def volatility_limit(returns) -> tuple[float, float]:
    if len(returns) < VOL_DAYS:
        return np.nan, 1.
    vol = float(np.std(list(returns)[-VOL_DAYS:], ddof=1) * np.sqrt(365))
    if not math.isfinite(vol):
        raise ValueError("Invalid portfolio volatility")
    return vol, min(1., TARGET_VOL / vol) if vol > 0 else 1.


def correlation_limit(correlation):
    return .5 if correlation > CORR_LIMIT else 1.


def _trade(values, capital, weights, etf_open):
    """Restrict the ETF sleeve to its trading calendar. Fund all trading costs from equity."""
    desired = capital * weights
    if not etf_open:
        desired[1] = values[1]
        # Solve y + frozen_etf <= scale * (capital - fee * |y - current_crypto|).
        # When the frozen sleeve alone exceeds the cap only crypto can go to zero.
        limit = capital * weights.sum() - values[1]
        signed_fee = weights.sum() * ALLOC_COST * (1 if limit >= values[0] else -1)
        affordable = (limit + signed_fee * values[0]) / (1 + signed_fee)
        desired[0] = min(desired[0], max(0., affordable))
    changes = np.abs(desired - values)
    cost = changes.sum() * ALLOC_COST
    if etf_open:
        values = weights * (capital - cost)
    else:
        values = np.array([min(desired[0], max(0., capital - cost - values[1])), values[1]])
    cash = capital - cost - values.sum()
    if cash < -1e-10:
        raise ValueError("Risk overlay would borrow cash")
    return values, max(0., cash), changes, cost


def simulate_risk(daily: pd.DataFrame, *, limits=RiskLimits(), etf_sessions=None, on_alert=None):
    """Allocate at t from information through t-1. Columns are crypto and ETF, in that order."""
    if (daily.shape[1] != 2 or len(daily) < LOOKBACK + 2 or not isinstance(daily.index, pd.DatetimeIndex)
            or daily.index.tz is None
            or not daily.index.equals(pd.date_range(daily.index[0], periods=len(daily), freq="D"))
            or not np.isfinite(daily.to_numpy()).all() or not daily.gt(0).all().all()):
        raise ValueError("Expected two positive NAVs on a continuous daily clock")
    returns = daily.pct_change(fill_method=None).iloc[1:]
    corr = returns.iloc[:, 0].rolling(CORR_DAYS).corr(returns.iloc[:, 1])
    corr = corr.where(np.isfinite(corr)).clip(-1., 1.)
    past = deque(maxlen=VOL_DAYS)
    throttle = DrawdownThrottle()
    start = returns.index[LOOKBACK - 1]
    nav = {start: 1.}
    cash, scale, dd_cap = 1., 1., 1.
    values = np.zeros(2)
    fills, log = [], []
    pending = None
    for i in range(LOOKBACK, len(returns)):
        date, previous = returns.index[i], returns.index[i - 1]
        capital = nav[previous]
        realized, vol_cap = volatility_limit(past)
        rho = corr.iloc[i - 1]
        corr_cap = correlation_limit(rho)
        new_scale = min(vol_cap if limits.volatility else 1., dd_cap if limits.drawdown else 1.,
                        corr_cap if limits.correlation else 1.)
        monthly = i == LOOKBACK or date.month != previous.month
        if monthly:
            pending = target_weights(returns.iloc[i - LOOKBACK:i], "risk_parity")
        etf_open = etf_sessions is None or date in etf_sessions
        turnover, cost = 0., 0.
        if pending is not None or new_scale != scale or new_scale < 1.:
            # Within a month, preserve the relative split of the drifted risky sleeves.
            base = pending if pending is not None else values / values.sum()
            weights = base * new_scale
            values, cash, changes, cost = _trade(values, capital, weights, etf_open)
            turnover = float(changes.sum() / capital)
            fills.extend([date] * int(np.count_nonzero(changes > 1e-12)))
            pending = None if etf_open else base
        scale = new_scale
        effective = values / (capital - cost)
        values *= 1 + returns.iloc[i].to_numpy()
        nav[date] = float(cash + values.sum())
        past.append(nav[date] / capital - 1)
        prior_cap = dd_cap
        dd_cap, entered = throttle.update(nav[date])
        drawdown = nav[date] / throttle.peak - 1
        alert = entered and limits.drawdown
        if alert:
            message = f"{date.date()} 组合回撤 {drawdown:.2%}，下一交易时点限仓 25%，请人工复核。"
            if on_alert is not None:
                on_alert(message)
            else:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
        log.append(dict(date=date, last_input_date=previous, nav=nav[date], drawdown=drawdown,
                        vol_20d=realized, correlation_30d=rho, vol_limit=vol_cap, dd_limit=prior_cap,
                        corr_limit=corr_cap, scale=scale, exposure=effective.sum(), crypto=effective[0],
                        etf=effective[1], cash=cash / (capital - cost), etf_open=etf_open,
                        turnover=turnover, cost=cost, next_dd_limit=dd_cap, alert=alert))
    return BacktestResult(pd.Series(nav), pd.DatetimeIndex(fills, tz="UTC")), pd.DataFrame(log).set_index("date")
