"""Multi-instrument partial fills against the frozen futures margin model."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np
import pandas as pd

from quant_lab.comparison import BacktestResult
from quant_lab.config import CryptoAsset
from quant_lab.runners.futures_lab import (
    CLEARANCE_FEE, FUTURES_FEE, INTERVAL, LEVERAGE, MAINTENANCE_MARGIN, MAX_NOTIONAL, SLIPPAGE, Position,
)
from quant_lab.signals.futures_cta_core import CarverParameters, target_position

CAPITAL = 100_000
MIN_TRADE_NOTIONAL = 15
EVENT_COLUMNS = ("timestamp", "symbol", "event", "signed_qty", "notional_usdt", "amount_usdt")
END_OF_BAR = INTERVAL - pd.Timedelta(milliseconds=1)


@dataclass(frozen=True)
class FuturesTape:
    index: pd.DatetimeIndex
    assets: tuple[CryptoAsset, ...]
    execution_open: np.ndarray
    mark_open: np.ndarray
    mark_high: np.ndarray
    mark_low: np.ndarray
    mark_close: np.ndarray
    rate: np.ndarray

    @classmethod
    def build(cls, assets, data) -> FuturesTape:
        frames = [data[asset.nautilus_symbol] for asset in assets]
        clock = frames[0].index
        if not all(frame.index.equals(clock) for frame in frames):
            raise ValueError("Every contract must share the same 4-hour clock")
        columns = ["f_open", "m_open", "m_high", "m_low", "m_close", "rate"]
        return cls(clock, tuple(assets), *(np.column_stack([frame[k] for frame in frames]) for k in columns))


@dataclass
class Simulation:
    result: BacktestResult
    events: pd.DataFrame


class IsolatedBroker:
    """Free cash funds each position. An isolated liquidation consumes that position's collateral."""

    def __init__(self, assets: tuple[CryptoAsset, ...], cost_multiplier: float) -> None:
        self.assets = assets
        self.lots = [10 ** asset.size_precision for asset in assets]
        self.cash = float(CAPITAL)
        self.positions: list[Position | None] = [None] * len(assets)
        self.cost = (FUTURES_FEE + SLIPPAGE) * cost_multiplier
        self.events: list[tuple] = []
        self.fills = []
        self.closed = []

    def equity(self, marks: np.ndarray) -> float:
        return self.cash + sum(pos.balance(float(marks[i])) for i, pos in enumerate(self.positions) if pos is not None)

    def settle(self, index: int, mark: float, rate: float, ts: pd.Timestamp) -> None:
        pos = self.positions[index]
        if pos is not None and isfinite(rate):
            transfer = -pos.qty * mark * rate
            pos.isolated_cash += transfer
            self.events.append((ts, self.assets[index].nautilus_symbol, "funding", pos.qty, 0.0, transfer))

    def check_margin(self, index: int, mark: float, ts: pd.Timestamp) -> bool:
        pos = self.positions[index]
        if pos is None or pos.balance(mark) > abs(pos.qty) * mark * (MAINTENANCE_MARGIN + CLEARANCE_FEE):
            return False
        notional = abs(pos.qty) * mark
        self.events.append((ts, self.assets[index].nautilus_symbol, "liquidation", -pos.qty,
                            notional, notional * CLEARANCE_FEE))
        self.fills.append(ts)
        self.closed.append((ts, -pos.committed_cash))
        self.positions[index] = None
        return True

    def quantize(self, index: int, absolute_qty: float) -> float:
        lots = self.lots[index]
        return floor(max(0.0, absolute_qty) * lots + 1e-9) / lots

    def reduce(self, index: int, quantity: float, price: float, ts: pd.Timestamp) -> bool:
        pos = self.positions[index]
        assert pos is not None
        if quantity <= 0 or (quantity * price < MIN_TRADE_NOTIONAL and quantity < abs(pos.qty)):
            return False
        fraction = min(1.0, quantity / abs(pos.qty))
        signed = -quantity if pos.qty > 0 else quantity
        notional = quantity * price
        fee = notional * self.cost
        principal = fraction * pos.committed_cash
        proceeds = max(0.0, fraction * pos.balance(price) - fee)
        self.cash += proceeds
        self.closed.append((ts, proceeds - principal))
        self.events.append((ts, self.assets[index].nautilus_symbol, "reduce", signed, notional, fee))
        self.fills.append(ts)
        if fraction >= 1 - 1e-12:
            self.positions[index] = None
        else:
            pos.qty += signed
            pos.isolated_cash *= 1 - fraction
            pos.committed_cash -= principal
        return True

    def increase(self, index: int, side: int, quantity: float, price: float, ts: pd.Timestamp) -> None:
        maximum = self.cash / (price * (1 / LEVERAGE + self.cost))
        quantity = self.quantize(index, min(maximum, quantity))
        notional = quantity * price
        if notional < MIN_TRADE_NOTIONAL:
            return
        fee = notional * self.cost
        margin = notional / LEVERAGE
        self.cash -= margin + fee
        signed = side * quantity
        pos = self.positions[index]
        if pos is None:
            self.positions[index] = Position(signed, price, margin, margin + fee)
        else:
            assert pos.qty * side > 0
            pos.future_entry = (abs(pos.qty) * pos.future_entry + notional) / (abs(pos.qty) + quantity)
            pos.qty += signed
            pos.isolated_cash += margin
            pos.committed_cash += margin + fee
        self.events.append((ts, self.assets[index].nautilus_symbol, "increase", signed, notional, fee))
        self.fills.append(ts)


def simulate_carver(
    tape: FuturesTape, forecast: np.ndarray, vol: np.ndarray, params: CarverParameters, cost_multiple=1,
) -> Simulation:
    if forecast.shape != tape.execution_open.shape or vol.shape != forecast.shape:
        raise ValueError("Forecast and volatility must match the execution clock and asset order")
    broker = IsolatedBroker(tape.assets, cost_multiple)
    n_assets = len(tape.assets)
    weight = 1 / n_assets
    nav = np.empty(len(tape.index))
    for i, ts in enumerate(tape.index):
        open_marks = tape.mark_open[i]
        closed_at_open = set()
        for j in range(n_assets):
            if broker.positions[j] is not None:
                broker.settle(j, open_marks[j], tape.rate[i, j], ts)
                if broker.check_margin(j, open_marks[j], ts):
                    closed_at_open.add(j)

        equity = broker.equity(open_marks)
        increases = []
        for j in range(n_assets):
            if j in closed_at_open or not isfinite(forecast[i, j]):
                continue
            price = float(tape.execution_open[i, j])
            target, maximum = target_position(
                equity, weight, params.vol_target, vol[i, j], forecast[i, j], price, MAX_NOTIONAL,
            )
            pos = broker.positions[j]
            current = pos.qty if pos is not None else 0.0
            if abs(target - current) <= params.inertia * maximum:
                continue
            side = 1 if target > 0 else -1
            target = side * broker.quantize(j, abs(target))
            if pos is not None and current * target <= 0:
                if not broker.reduce(j, abs(current), price, ts):
                    continue
                current = 0.0
            elif abs(target) < abs(current):
                broker.reduce(j, broker.quantize(j, abs(current) - abs(target)), price, ts)
                continue
            if abs(target) > abs(current):
                increases.append((j, side, abs(target) - abs(current), price))
        for j, side, amount, price in increases:
            broker.increase(j, side, amount, price, ts)

        liquidation_time = ts + END_OF_BAR
        for j, pos in enumerate(broker.positions):
            if pos is not None:
                worst_mark = tape.mark_low[i, j] if pos.qty > 0 else tape.mark_high[i, j]
                broker.check_margin(j, worst_mark, liquidation_time)
        nav[i] = broker.equity(tape.mark_close[i])
    equity = pd.Series(nav, index=tape.index + INTERVAL, name="equity")
    if equity.index[-1].hour < 20:
        equity = equity.loc[equity.index < equity.index[-1].normalize()]
    closed = pd.DataFrame(broker.closed, columns=["timestamp", "pnl"])
    pnls = pd.Series(closed["pnl"].to_numpy(), index=pd.DatetimeIndex(closed["timestamp"], tz="UTC"), dtype=float)
    result = BacktestResult(equity, pd.DatetimeIndex(broker.fills, tz="UTC"), pnls)
    return Simulation(result, pd.DataFrame(broker.events, columns=EVENT_COLUMNS))
