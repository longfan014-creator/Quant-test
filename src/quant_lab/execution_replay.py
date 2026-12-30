"""Causal buy-side market replay on public USD-M snapshots and aggregate trades.

Quantities inside the matching engine are integer milli-BTC. Prices are USDT.
The counterfactual orders never alter later observed market data.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isclose, isfinite

UNIT = 1000
HORIZON = 300_000
MARKOUT = 5_000
MAX_AGE = 1_000
ALGORITHMS = ("Taker", "TWAP", "OBI")


def lots(value):
    raw = float(value) * UNIT
    if raw < 0 or not isfinite(raw) or abs(raw - round(raw)) > 1e-6:
        raise ValueError("Invalid BTCUSDT contract quantity")
    return round(raw)


@dataclass(frozen=True, slots=True)
class Book:
    time: int
    available: int
    uid: int
    bids: tuple[tuple[float, int], ...]
    asks: tuple[tuple[float, int], ...]

    @property
    def mid(self):
        return (self.bids[0][0] + self.asks[0][0]) / 2

    @property
    def obi(self):
        bid = sum(q for _, q in self.bids[:5])
        ask = sum(q for _, q in self.asks[:5])
        return (bid - ask) / (bid + ask)


@dataclass(frozen=True, slots=True)
class Trade:
    time: int
    uid: int
    price: float
    normal: int
    buyer_maker: bool


class MissingData(ValueError):
    pass


class Tape:
    """The client sees received five-level quotes. Venue fills use exchange-time twenty-level books."""

    def __init__(self, five, twenty, trades):
        self.client = []
        for quote in sorted(five, key=lambda b: (b.available, b.uid)):
            if not self.client or quote.uid > self.client[-1].uid:
                self.client.append(quote)
        self.books = sorted(twenty, key=lambda b: (b.time, b.uid))
        self.trades = sorted(trades, key=lambda t: (t.time, t.uid))
        if not self.client or not self.books or not self.trades:
            raise MissingData("All three market streams are required")
        self.client_times = [b.available for b in self.client]
        self.book_times = [b.time for b in self.books]
        self.trade_times = [t.time for t in self.trades]
        self.start = max(self.client_times[0], self.book_times[0], self.trade_times[0])
        self.end = min(self.client_times[-1], self.book_times[-1], self.trade_times[-1])
        self.gaps = []
        for name, times in (("depth5_rx", self.client_times), ("depth20", self.book_times)):
            self.gaps.extend((a, b, name) for a, b in zip(times, times[1:]) if b - a > MAX_AGE)
        ordered = sorted(trades, key=lambda t: t.uid)
        self.gaps.extend((min(a.time, b.time), max(a.time, b.time), "aggregate_id")
                         for a, b in zip(ordered, ordered[1:]) if b.uid != a.uid + 1)

    def validate(self, start):
        end = start + HORIZON + MARKOUT
        if start < self.start or end > self.end:
            raise MissingData("outside joint coverage")
        for left, right, name in self.gaps:
            if left < end and right > start:
                raise MissingData(f"{name} gap at {left}")

    def at(self, now, *, client=False):
        times = self.client_times if client else self.book_times
        pos = bisect_right(times, now) - 1
        if pos < 0:
            raise MissingData("No previous quote")
        quote = (self.client if client else self.books)[pos]
        if now - quote.time > MAX_AGE:
            raise MissingData(f"Stale quote at {now}")
        return quote

    def sells(self, begin, end):
        # Exclude ambiguous trades at either boundary of the resting interval.
        for pos in range(bisect_right(self.trade_times, begin), bisect_left(self.trade_times, end)):
            trade = self.trades[pos]
            if trade.buyer_maker and trade.normal:
                yield trade


@dataclass(frozen=True)
class ExecutionConfig:
    quantity: int = 5 * UNIT
    latency_ms: int = 50
    maker_bps: float = 2.
    taker_bps: float = 5.
    queue_multiple: int = 1
    obi_limit: float = .20
    rest_ms: int = 15_000
    cancel_ack_ms: int = 250

    def __post_init__(self):
        if self.quantity < 10 or self.quantity % 10:
            raise ValueError("Ten equal child orders require a positive multiple of 0.010 BTC")
        if not (0 <= self.latency_ms < 1000 and self.queue_multiple >= 1
                and 0 < self.rest_ms and 0 <= self.cancel_ack_ms
                and self.rest_ms + self.cancel_ack_ms + 2 * self.latency_ms < 29_000):
            raise ValueError("Invalid queue or overlapping child order timing")
        if not all(isfinite(v) for v in (self.maker_bps, self.taker_bps, self.obi_limit)):
            raise ValueError("Non-finite execution parameter")


def queue_fills(sells, price, ahead, remaining):
    """No cancellation credit. A trade below our bid clears the queue, but volume is capped."""
    for trade in sells:
        if trade.price > price:
            continue
        available = trade.normal
        if trade.price == price:
            consumed = min(ahead, available)
            ahead -= consumed
            available -= consumed
        else:
            ahead = 0
        taken = min(remaining, available)
        if taken:
            yield trade, taken
            remaining -= taken
        if not remaining:
            break


class ParentOrder:
    def __init__(self, tape, start, algorithm, config):
        self.tape, self.start, self.algorithm, self.cfg = tape, start, algorithm, config
        self.ref = tape.at(start, client=True).mid
        self.meta = dict(start_ms=start, algorithm=algorithm)
        self.orders, self.fills = [], []
        self.remaining = config.quantity
        self.used_books = set()

    def _fill(self, child, time, price, size, book, *, trade=None, level=0):
        maker = trade is not None
        if not (0 < size <= self.remaining and self.start <= time < self.start + HORIZON):
            raise ValueError("Overfill or late fill")
        self.remaining -= size
        q = size / UNIT
        mid = book.mid
        touch = price if maker else book.asks[0][0]
        after1 = self.tape.at(time + 1000).mid
        after5 = self.tape.at(time + MARKOUT).mid
        self.fills.append(dict(
            **self.meta, child=child, time_ms=time, book_uid=book.uid, trade_id=trade.uid if maker else None,
            liquidity="maker" if maker else "taker", level=level, qty_btc=q, price=price,
            arrival_mid=self.ref, mid=mid, mid_1s=after1, mid_5s=after5,
            fee=q * price * (self.cfg.maker_bps if maker else self.cfg.taker_bps) / 10000,
            timing=q * (mid - self.ref), spread=q * (touch - mid), sweep=q * (price - touch),
            adverse_1s=q * (mid - after1), adverse_5s=q * (mid - after5),
            markout_cost_5s=q * (price - after5)))

    def take(self, child, sent, quantity, reason):
        arrival = sent + self.cfg.latency_ms
        book = self.tape.at(arrival)
        if book.uid in self.used_books:
            raise MissingData("Cannot consume the same snapshot twice")
        self.used_books.add(book.uid)
        left = quantity
        for level, (price, volume) in enumerate(book.asks, 1):
            fill = min(left, volume)
            if fill:
                self._fill(child, arrival, price, fill, book, level=level)
                left -= fill
            if not left:
                break
        self.orders.append(dict(**self.meta, child=child, reason=reason, sent_ms=sent, venue_ms=arrival,
                                book_uid=book.uid, requested_btc=quantity / UNIT,
                                filled_btc=(quantity - left) / UNIT,
                                result="filled" if not left else "insufficient_depth"))

    def post(self, child, sent, quantity, visible):
        arrival = sent + self.cfg.latency_ms
        cancel = arrival + self.cfg.rest_ms
        book = self.tape.at(arrival)
        limit = visible.bids[0][0]
        left = quantity
        ahead = dict(book.bids).get(limit, 0) * self.cfg.queue_multiple
        if limit >= book.asks[0][0] or limit < book.bids[-1][0]:
            result = "post_only_reject" if limit >= book.asks[0][0] else "unseen_queue"
            cancel = arrival
        else:
            for trade, filled in queue_fills(self.tape.sells(arrival, cancel), limit, ahead, quantity):
                self._fill(child, trade.time, limit, filled, self.tape.at(trade.time), trade=trade)
                left -= filled
            result = "cancelled" if left else "filled"
        self.orders.append(dict(**self.meta, child=child, reason="obi_post", sent_ms=sent,
                                venue_ms=arrival, book_uid=book.uid, limit_price=limit, queue_btc=ahead / UNIT,
                                requested_btc=quantity / UNIT, filled_btc=(quantity - left) / UNIT, result=result,
                                cancel_effective_ms=cancel if result == "cancelled" else None))
        if left:
            self.take(child, cancel + self.cfg.cancel_ack_ms, left, "residual")

    def run(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError("Unknown algorithm")
        n = 1 if self.algorithm == "Taker" else 10
        for child in range(n):
            sent = self.start + child * HORIZON // n
            visible = self.tape.at(sent, client=True)
            index = len(self.orders)
            size = self.cfg.quantity // n
            if self.algorithm == "OBI" and visible.obi <= self.cfg.obi_limit:
                self.post(child, sent, size, visible)
            else:
                self.take(child, sent, size, "obi_cross" if self.algorithm == "OBI" else self.algorithm)
            self.orders[index].update(obi=visible.obi, signal_uid=visible.uid,
                                      signal_time_ms=visible.time, signal_available_ms=visible.available)
        if n > 1 and self.remaining:
            self.take(10, self.start + HORIZON - 1000, self.remaining, "deadline")
        return self.metrics()

    def metrics(self):
        target = self.cfg.quantity / UNIT
        missing = self.remaining / UNIT
        done = target - missing
        notional = sum(row["qty_btc"] * row["price"] for row in self.fills)
        if not isclose(sum(f["qty_btc"] for f in self.fills), done, abs_tol=1e-9):
            raise ValueError("Unbalanced fill ledger")
        end_mid = self.tape.at(self.start + HORIZON).mid
        opportunity = missing * (end_mid - self.ref)
        costs = {k: sum(row[k] for row in self.fills) for k in
                 ("fee", "timing", "spread", "sweep", "adverse_1s", "adverse_5s", "markout_cost_5s")}
        realized = notional - done * self.ref
        if not isclose(realized, costs["timing"] + costs["spread"] + costs["sweep"], abs_tol=1e-7):
            raise ValueError("Execution cost decomposition failed")
        shortfall = realized + costs["fee"] + opportunity
        scale = 10000 / (target * self.ref)
        maker = sum(f["qty_btc"] for f in self.fills if f["liquidity"] == "maker")
        return dict(**self.meta, arrival_mid=self.ref, deadline_mid=end_mid, target_btc=target,
                    filled_btc=done, unfilled_btc=missing, complete=not self.remaining,
                    maker_btc=maker, fills=len(self.fills), orders=len(self.orders),
                    last_fill_ms=max((f["time_ms"] for f in self.fills), default=None),
                    vwap=notional / done if done else None,
                    slippage_bps=realized * 10000 / (done * self.ref) if done else None,
                    opportunity_bps=opportunity * scale, no_fee_is_bps=(realized + opportunity) * scale,
                    shortfall_usdt=shortfall, shortfall_bps=shortfall * scale,
                    **{f"{k}_bps": value * scale for k, value in costs.items()})
