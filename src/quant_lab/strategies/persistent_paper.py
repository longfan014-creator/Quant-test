"""Reuse the CTA signals with a transactionally persisted spot paper account."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from time import monotonic
from uuid import uuid4

import pandas as pd
import psutil
from nautilus_trader.model.data import Bar

from quant_lab.paper_ledger import PaperLedger, PaperNotifier
from quant_lab.strategies.crypto_cta import CryptoTrendCTAConfig, CryptoTrendCTAStrategy

TAKER = 0.001
SLIPPAGE = 0.0002
TRADE_HEARTBEAT_SEC = 45


class PersistentPaperCTA(CryptoTrendCTAStrategy):
    def __init__(self, config: CryptoTrendCTAConfig, ledger: PaperLedger, restart) -> None:
        super().__init__(config)
        self.ledger = ledger
        self.restart = restart
        self.run_id = uuid4().hex
        self.started = False
        self.start_at = monotonic()
        self.last_tick = self.start_at
        self.saw_tick = False
        self.last_health = None
        self.health_sample_at = 0.0
        self.process = psutil.Process()
        self.step = pd.Timedelta(self._bar_types[0].spec.timedelta)
        self.history_target = max(config.trend_ema_period, config.entry_lookback + 1, config.atr_period + 2)
        self.last_close_slot = {}
        self.inflight = {}
        self.history = {}
        self.delayed_live = {}
        self.cash = float(ledger.state["cash"])
        self.quantities = {iid: float(ledger.state["qty"].get(str(iid), 0.0)) for iid in self._instrument_ids}
        self.fill = None
        self.notifier = PaperNotifier()
        self.worker = ThreadPoolExecutor(max_workers=1) if self.notifier.enabled else None
        self.sending = None
        for iid in self._instrument_ids:
            market = ledger.state["market"].get(str(iid))
            if market is None:
                continue
            self._highs[iid].extend(market["high"])
            self._lows[iid].extend(market["low"])
            self._closes[iid].extend(market["close"])
            self._ema[iid] = market["ema"]
            self._last_close[iid] = market["close"][-1]
            if market["peak"] is not None:
                self._highest_since_entry[iid] = market["peak"]
            self.last_close_slot[iid] = pd.Timestamp(market["slot"])

    def on_start(self) -> None:
        self.started = True
        super().on_start()
        self.subscribe_trade_ticks(self._instrument_ids[0])
        self.clock.set_timer("paper_health", timedelta(seconds=5), callback=self._on_timer)
        for bt in self._bar_types:
            self._request_history(bt)

    def _request_history(self, bt) -> None:
        iid = bt.instrument_id
        now = self.clock.utc_now()
        last = self.last_close_slot.get(iid)
        limit = min(950, self.history_target * 3 + 5)
        start = last - self.step if last is not None else now.floor(self.step) - (limit - 1) * self.step
        # A long downtime is read in pages so every held position's watermark is rebuilt.
        end = min(now, start + (limit - 1) * self.step)
        self.history[iid] = {}
        self.inflight[iid] = monotonic()
        self.request_bars(bt, start=start, end=end, limit=limit,
                          callback=lambda _request_id: self._complete_history(bt))

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type.instrument_id in self.inflight:
            self.history[data.bar_type.instrument_id][self._slot(data)] = data

    def _complete_history(self, bt) -> None:
        iid = bt.instrument_id
        if iid not in self.inflight:
            return
        try:
            for slot, bar in sorted(self.history.pop(iid).items()):
                if slot > self.clock.utc_now() or (iid in self.last_close_slot and slot <= self.last_close_slot[iid]):
                    continue
                self._append_indicators(iid, float(bar.high), float(bar.low), float(bar.close))
                if self.quantities[iid] > 0:
                    self._highest_since_entry[iid] = max(
                        self._highest_since_entry.get(iid, 0.0), float(bar.high),
                    )
                self.last_close_slot[iid] = slot
            self.ledger.commit(self._snapshot())
            self.inflight.pop(iid)
            pending = self.delayed_live.pop(iid, None)
            if pending is not None:
                self.on_bar(pending)
        except Exception:
            self.restart("failed to persist history")

    def _slot(self, bar: Bar) -> pd.Timestamp:
        return pd.Timestamp(bar.ts_event, unit="ns", tz="UTC").ceil(self.step)

    def on_trade_tick(self, tick) -> None:
        if self.clock.timestamp_ns() - tick.ts_event < 10_000_000_000:
            self.last_tick = monotonic()
            self.saw_tick = True

    def on_bar(self, bar: Bar) -> None:
        iid, slot = bar.bar_type.instrument_id, self._slot(bar)
        previous = self.last_close_slot.get(iid)
        if previous is not None and slot <= previous:
            return
        if iid in self.inflight:
            if iid not in self.delayed_live or slot > self._slot(self.delayed_live[iid]):
                self.delayed_live[iid] = bar
            return
        if previous is None or slot - previous != self.step:
            self.delayed_live[iid] = bar
            self._request_history(bar.bar_type)
            return
        fresh = self.clock.utc_now() - slot < pd.Timedelta(seconds=20)
        self.fill = None
        self.active_ts = bar.ts_event
        try:
            if fresh and self.saw_tick and monotonic() - self.last_tick < TRADE_HEARTBEAT_SEC:
                # Wait for all assets' warmup and block signals while another asset is stale.
                if self._warm_count(slot - self.step) == len(self._instrument_ids):
                    super().on_bar(bar)
                else:
                    self._append_indicators(iid, float(bar.high), float(bar.low), float(bar.close))
            else:
                self._append_indicators(iid, float(bar.high), float(bar.low), float(bar.close))
            self.last_close_slot[iid] = slot
            stamp = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC").to_pydatetime(warn=False)
            equity = self._mark_to_market_equity() if fresh else None
            self.ledger.commit(self._snapshot(), stamp, equity, self.fill)
        except Exception:
            self.restart("failed to persist live bar")

    def _warm_count(self, expected) -> int:
        return sum(iid not in self.inflight and len(self._closes[iid]) >= self.history_target
                   and self.last_close_slot.get(iid, pd.Timestamp(0, tz="UTC")) >= expected
                   for iid in self._instrument_ids)

    def _on_timer(self, _event) -> None:
        now = monotonic()
        try:
            expected = (self.clock.utc_now() - pd.Timedelta(seconds=10)).floor(self.step)
            warmed = self._warm_count(expected)
            healthy = self.saw_tick and now - self.last_tick < TRADE_HEARTBEAT_SEC and warmed == len(self._instrument_ids)
            if healthy != self.last_health:
                self.log.info(f"Paper feed healthy={healthy}; warmed={warmed}/{len(self._instrument_ids)}")
                if self.last_health is not None:
                    self.ledger.alert(f"status:{self.run_id}:{int(now)}",
                                      "Paper market data recovered" if healthy else "Paper market data interrupted")
                self.last_health = healthy
            if now - self.health_sample_at >= 30:
                rss = self.process.memory_info().rss
                self.ledger.db.execute(
                    "INSERT INTO paper_health VALUES (now(), ?, ?, ?, ?, ?)",
                    [self.run_id, rss, now - self.start_at, healthy, warmed],
                )
                self.log.info(f"Paper heartbeat: {now - self.start_at:.0f}s, RSS={rss / (1024 ** 2):.1f} MiB, ready={warmed}/3")
                self.health_sample_at = now
            if self.saw_tick and now - self.last_tick < TRADE_HEARTBEAT_SEC:
                for bt in self._bar_types:
                    iid = bt.instrument_id
                    if iid not in self.inflight and self.last_close_slot.get(iid, pd.Timestamp(0, tz="UTC")) < expected:
                        self._request_history(bt)
            if any(now - since > 45 for since in self.inflight.values()) or now - self.last_tick > 120:
                self.ledger.alert(f"reconnect:{self.run_id}", "Paper feed watchdog rebuilding Binance connection")
                self.restart("live feed or historical request timed out")
            self._deliver()
        except Exception:
            self.restart("paper watchdog failed")

    def _deliver(self) -> None:
        if self.worker is None:
            return
        if self.sending is not None:
            key, future = self.sending
            if not future.done():
                return
            self.sending = None
            if future.exception() is not None:
                self.log.warning("Paper notification delivery failed; retrying from DuckDB outbox")
                return
            self.ledger.mark_sent(key)
        alert = self.ledger.oldest_alert()
        if alert is not None:
            key, message = alert
            self.sending = key, self.worker.submit(self.notifier.send, message)

    def _snapshot(self) -> dict:
        return {
            "cash": self.cash, "qty": {str(iid): qty for iid, qty in self.quantities.items()},
            "market": {str(iid): {
                "slot": self.last_close_slot[iid].isoformat(),
                "high": list(self._highs[iid]), "low": list(self._lows[iid]), "close": list(self._closes[iid]),
                "ema": self._ema[iid], "peak": self._highest_since_entry.get(iid),
            } for iid in self.last_close_slot},
        }

    def _mark_to_market_equity(self) -> float:
        return self.cash + sum(qty * self._last_close.get(iid, 0.0) for iid, qty in self.quantities.items())

    def _record_equity(self, ts, equity) -> None:
        # The ledger marks equity after execution, once per UTC day, in commit().
        pass

    def _net_quantity(self, iid) -> float:
        return self.quantities[iid]

    def _enter_volatility_targeted_long(self, iid, price, atr, total_equity) -> None:
        instrument = self.cache.instrument(iid)
        if instrument is None or self.cash < 20 or total_equity <= 0:
            return
        stop_distance = self.config.stop_atr_mult * atr / price
        if stop_distance <= 1e-6:
            return
        notional = min(total_equity * self.config.risk_per_trade / stop_distance,
                       total_equity * self.config.max_weight_per_asset, self.cash * 0.98)
        quantity = float(instrument.make_qty(notional / price))
        if notional >= 15 and quantity > 0:
            self._trade(iid, "BUY", quantity, price * (1 + SLIPPAGE))
            self._highest_since_entry[iid] = price

    def _exit_position(self, iid, price) -> None:
        self._trade(iid, "SELL", self.quantities[iid], price * (1 - SLIPPAGE))

    def _trade(self, iid, side, quantity, price) -> None:
        notional = quantity * price
        fee = notional * TAKER
        if side == "BUY":
            self.cash -= notional + fee
            self.quantities[iid] += quantity
        else:
            self.cash += notional - fee
            self.quantities[iid] -= quantity
        order_id = f"{iid}:{self.active_ts}:{side}"
        self.fill = (order_id, str(iid), side, quantity, price, fee)

    def on_stop(self) -> None:
        self.clock.cancel_timer("paper_health")
        self.unsubscribe_trade_ticks(self._instrument_ids[0])
        super().on_stop()

    def close_worker(self) -> None:
        if self.worker:
            self.worker.shutdown(wait=True, cancel_futures=True)
