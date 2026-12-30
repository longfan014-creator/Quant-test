"""Durable Binance USD-M paper CTA and frozen-history reconciliation."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pandas as pd
import requests
from nautilus_trader.adapters.binance.common.enums import BinanceAccountType
from nautilus_trader.adapters.binance.config import BinanceDataClientConfig
from nautilus_trader.adapters.binance.factories import BinanceLiveDataClientFactory
from nautilus_trader.adapters.binance.futures.types import BinanceFuturesMarkPriceUpdate
from nautilus_trader.config import CacheConfig, InstrumentProviderConfig, LiveExecEngineConfig, LoggingConfig, StrategyConfig, TradingNodeConfig
from nautilus_trader.live.node import TradingNode
from nautilus_trader.model.data import BarType, DataType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import ClientId, InstrumentId
from nautilus_trader.trading.strategy import Strategy

from quant_lab.comparison import BacktestResult, comparison
from quant_lab.config import CRYPTO_OOS_SPLIT, CRYPTO_START_DATE, CRYPTO_UNIVERSE, DATA_DIR, REPORTS_DIR
from quant_lab.data.market_http import market_get
from quant_lab.data.research_data import futures_history
from quant_lab.futures_paper_execution import BinarySleeve, FuturesEvent
from quant_lab.paper_ledger import PaperBatch, PaperJournal
from quant_lab.runners.futures_lab import INTERVAL, load_inputs, run_variant
from quant_lab.signals.futures_cta_core import BASE_TREND, BinaryForecast

ASSETS = CRYPTO_UNIVERSE
SYMBOLS = tuple(asset.nautilus_symbol for asset in ASSETS)
BAR_CHUNK = 120
FAPI = "https://fapi.binance.com/fapi/v1"
BINANCE = ClientId("BINANCE")
SETTINGS = {"model": "binary-futures-4h-v1", "symbols": list(SYMBOLS), "usd": 100_000}
PAPER_DB = DATA_DIR / "paper_futures.duckdb"


def ms(stamp):
    return stamp.value // 1_000_000


class BinanceFuturesHistory:
    """Fetch the closed or in-progress 4h market record and confirmed funding."""

    @staticmethod
    def _get(endpoint, **params):
        for attempt in range(3):
            try:
                response = market_get(f"{FAPI}/{endpoint}", params=params, timeout=(5, 15))
                response.raise_for_status()
                return response.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
                sleep(1 + attempt)

    @staticmethod
    def _symbol(symbol, first, last):
        params = {"symbol": symbol, "interval": "4h", "startTime": ms(first), "endTime": ms(last), "limit": BAR_CHUNK + 1}
        trades = BinanceFuturesHistory._get("klines", **params)
        marks = BinanceFuturesHistory._get("markPriceKlines", **params)
        rates = BinanceFuturesHistory._get("fundingRate", symbol=symbol, startTime=ms(first) - 120_000,
                                           endTime=ms(last) + 120_000, limit=1000)
        mark_by_time = {int(row[0]): row for row in marks}
        funding = {}
        for record in rates:
            ts = pd.Timestamp(int(record["fundingTime"]), unit="ms", tz="UTC")
            slot = ts.round(INTERVAL)
            if abs(slot - ts) > pd.Timedelta(minutes=2) or slot in funding:
                raise ValueError(f"{symbol}: unexpected funding clock at {ts}")
            funding[slot] = (float(record["fundingRate"]), float(record["markPrice"]))
        bars = {}
        for row in trades:
            start_ms = int(row[0])
            if start_ms not in mark_by_time:
                continue
            stamp = pd.Timestamp(start_ms, unit="ms", tz="UTC")
            rate, fund_mark = funding.get(stamp, (float("nan"), float("nan")))
            f_open, f_high, f_low, f_close = map(float, row[1:5])
            m_open, m_high, m_low, m_close = map(float, mark_by_time[start_ms][1:5])
            if not all(isfinite(v) and v > 0 for v in (f_open, f_high, f_low, f_close, m_open, m_high, m_low, m_close)):
                raise ValueError(f"{symbol}: invalid OHLC at {stamp}")
            if stamp.hour % 8 == 0 and not (isfinite(rate) and isfinite(fund_mark) and fund_mark > 0):
                continue  # Confirm the settlement before exposing the new slot.
            bars[stamp] = SimpleNamespace(f_open=f_open, f_high=f_high, f_low=f_low, f_close=f_close, m_open=m_open,
                                          m_high=m_high, m_low=m_low, m_close=m_close, rate=rate, funding_mark=fund_mark)
        return symbol, bars

    def fetch(self, first, last):
        with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as pool:
            return dict(pool.map(lambda symbol: self._symbol(symbol, first, last), SYMBOLS))


class NautilusOrderExecutor:
    """Order adapter for a separately configured Nautilus execution client."""

    def __init__(self, strategy: Strategy):
        self.strategy = strategy

    def submit_order(self, intent: FuturesEvent):
        if intent.kind not in {"entry", "rule_exit"}:
            raise ValueError("Only discretionary order intents can be submitted to a venue")
        iid = InstrumentId.from_str(f"{intent.symbol}-PERP.BINANCE")
        instrument = self.strategy.cache.instrument(iid)
        if instrument is None:
            raise ValueError(f"Missing venue instrument: {iid}")
        order = self.strategy.order_factory.market(
            instrument_id=iid, order_side=OrderSide.BUY if intent.qty > 0 else OrderSide.SELL,
            quantity=instrument.make_qty(abs(intent.qty)), time_in_force=TimeInForce.GTC,
            reduce_only=intent.kind == "rule_exit",
        )
        self.strategy.submit_order(order)


class PaperAccountExecutor:
    def __init__(self, journal, first=None):
        self.journal = journal
        saved = journal.state or {}
        self.cursor = pd.Timestamp(saved["cursor"]) if saved else first
        self.active = saved.get("active", False)
        self.pending = []
        self.sleeves, self.signals = {}, {}
        for asset in ASSETS:
            symbol = asset.nautilus_symbol
            state = saved.get("sleeves", {}).get(symbol, {})
            self.sleeves[symbol] = BinarySleeve(symbol, state.get("cash", SETTINGS["usd"] / len(ASSETS)),
                                                asset.size_precision, BASE_TREND, position=state.get("position"))
            self.signals[symbol] = BinaryForecast(saved=saved.get("signals", {}).get(symbol))

    def snapshot(self):
        return {"cursor": self.cursor.isoformat(), "active": self.active,
                "sleeves": {s: x.snapshot() for s, x in self.sleeves.items()},
                "signals": {s: x.snapshot() for s, x in self.signals.items()}}

    def flush(self):
        if self.pending:
            self.journal.commit(self.snapshot(), self.pending)
            self.pending.clear()

    def submit_order(self, intent: FuturesEvent, batch: PaperBatch):
        ts, symbol, kind, qty, price, amount = intent.ts, intent.symbol, intent.kind, intent.qty, intent.price, intent.amount
        if kind == "funding":
            batch.events.append((ts, symbol, kind, qty, price, amount))
        else:
            batch.events.append((ts, symbol, f"order:{kind}", qty, price, 0.0))
            batch.events.append((ts, symbol, f"fill:{kind}", qty, price, amount))
            if intent.pnl is not None:
                batch.events.append((ts, symbol, "realized_pnl", qty, price, intent.pnl))

    def open_slot(self, slot, bars):
        if self.cursor != slot or self.active:
            raise ValueError(f"Out-of-order open {slot}")
        batch = PaperBatch(f"open:{slot.isoformat()}")
        for s, row in bars.items():
            for event in self.sleeves[s].open_bar(slot, row.f_open, row.m_open, row.rate, row.funding_mark,
                                                  self.signals[s].before_open()):
                self.submit_order(event, batch)
        self.active = True
        self.pending.append(batch)

    def close_slot(self, slot, bars):
        if self.cursor != slot or not self.active:
            raise ValueError(f"Out-of-order close {slot}")
        batch = PaperBatch(f"close:{slot.isoformat()}")
        for s, row in bars.items():
            event = self.sleeves[s].close_bar(slot, row.m_high, row.m_low)
            if event is not None:
                self.submit_order(event, batch)
            self.signals[s].observe(row.f_high, row.f_low, row.f_close)
        batch.marks.append((slot + INTERVAL, sum(self.sleeves[s].equity(bars[s].m_close) for s in SYMBOLS),
                            sum(book.cash for book in self.sleeves.values())))
        self.active = False
        self.cursor += INTERVAL
        self.pending.append(batch)

    def observe_mark(self, symbol, stamp, price):
        if self.active and self.cursor <= stamp < self.cursor + INTERVAL:
            event = self.sleeves[symbol].breach(stamp, price)
            if event is not None:
                batch = PaperBatch(f"mark-liquidation:{self.cursor.isoformat()}:{symbol}")
                self.submit_order(event, batch)
                self.pending.append(batch)
                self.flush()


def sync_clock(executor, source, now, *, open_current=True, subscribe=None):
    """Replay missing slots in order. A missing symbol/settlement blocks the cursor."""
    latest = now.floor(INTERVAL)
    while executor.cursor < latest or (open_current and executor.cursor == latest and not executor.active):
        last = min(latest if open_current else latest - INTERVAL, executor.cursor + (BAR_CHUNK - 1) * INTERVAL)
        frames = source.fetch(executor.cursor, last)
        for slot in pd.date_range(executor.cursor, last, freq=INTERVAL):
            if not all(slot in frames.get(s, {}) for s in SYMBOLS):
                executor.flush()
                return False
            bars = {s: frames[s][slot] for s in SYMBOLS}
            if not executor.active:
                executor.open_slot(slot, bars)
            if slot < latest:
                executor.close_slot(slot, bars)
        executor.flush()
    if subscribe is not None:
        subscribe()
    return True


def initialize(executor, history, now):
    if executor.cursor is not None:
        return
    first = now.floor(INTERVAL)
    archive = {s: futures_history(s, "klines").loc[CRYPTO_START_DATE:] for s in SYMBOLS}
    last = min(frame.index[-1] for frame in archive.values())
    stop = min(first, last + INTERVAL)
    for s, frame in archive.items():
        for row in frame.loc[frame.index < stop].itertuples():
            executor.signals[s].observe(row.high, row.low, row.close)
    while stop < first:
        end = min(first - INTERVAL, stop + (BAR_CHUNK - 1) * INTERVAL)
        frames = history.fetch(stop, end)
        for stamp in pd.date_range(stop, end, freq=INTERVAL):
            for s in SYMBOLS:
                row = frames[s][stamp]
                executor.signals[s].observe(row.f_high, row.f_low, row.f_close)
        stop = end + INTERVAL
    executor.cursor = first
    # A new account starts flat in the in-progress bar and first trades at the next open.
    executor.active = True
    executor.pending.append(PaperBatch(f"bootstrap:{first.isoformat()}"))
    executor.flush()


@dataclass(frozen=True)
class FuturesSummary:
    at: pd.Timestamp
    equity: float
    opening_equity: float | None
    positions: dict[str, float]
    funding: float
    liquidations: int
    replayed: int
    replay_liquidations: int
    synced_today: int


def sync_once(path=PAPER_DB, *, history=None, now=None):
    """Complete the REST backlog, then mark the open slot without finalizing its signal."""
    history = history or BinanceFuturesHistory()
    now = pd.Timestamp.now(tz="UTC") if now is None else now.tz_convert("UTC")
    midnight = now.tz_convert("Asia/Shanghai").normalize().tz_convert("UTC")
    slot = now.floor(INTERVAL)
    journal = PaperJournal(path, SETTINGS)
    try:
        account = PaperAccountExecutor(journal)
        initialize(account, history, now)
        start = account.cursor
        if start > slot:
            raise ValueError("模拟盘账本时间晚于当前时间")
        before = journal.db.execute("SELECT count(*) FROM journal_events WHERE event='fill:liquidation'").fetchone()[0]
        if not sync_clock(account, history, now, open_current=False):
            raise RuntimeError(f"缺少行情或资金费结算，补账停在 {account.cursor}")
        frames = history.fetch(slot, slot)
        if any(slot not in frames.get(s, {}) for s in SYMBOLS):
            raise RuntimeError(f"{slot} 的实时标记价或资金费尚未齐备")
        current = {s: frames[s][slot] for s in SYMBOLS}
        if not account.active:
            account.open_slot(slot, current)
            account.flush()
        for s, row in current.items():
            position = account.sleeves[s].position
            if position is not None:
                account.observe_mark(s, now, row.m_low if position.qty > 0 else row.m_high)
        equity = sum(account.sleeves[s].equity(row.m_close) for s, row in current.items())
        positions = {s: book.position.qty if book.position else 0.0 for s, book in account.sleeves.items()}
        opening = journal.db.execute("SELECT equity FROM journal_nav WHERE ts=?", [midnight]).fetchone()
        funding, liquidations, total = journal.db.execute("""
            SELECT coalesce(sum(amount) FILTER (WHERE event='funding' AND ts>=?), 0),
                   count(*) FILTER (WHERE event='fill:liquidation' AND ts>=?),
                   count(*) FILTER (WHERE event='fill:liquidation') FROM journal_events
        """, [midnight, midnight]).fetchone()
        synced_today = journal.db.execute("""
            SELECT count(*) FROM journal_batches WHERE starts_with(batch, 'close:')
            AND committed_at >= ? AND committed_at < ?
        """, [midnight, midnight + pd.Timedelta(days=1)]).fetchone()[0]
        return FuturesSummary(now, equity, opening[0] if opening else None, positions, funding, liquidations,
                              int((slot - start) / INTERVAL), total - before, synced_today)
    finally:
        journal.close()


def format_summary(summary):
    positions = " · ".join(f"{s.removesuffix('USDT')} {q:+g}" for s, q in summary.positions.items())
    return (f"永续模拟盘 {summary.equity:,.2f} USDT · {positions} · 今日资金费 {summary.funding:+,.2f} USDT"
            f" · 补齐 {summary.replayed} 根 4h · 本次强平 {summary.replay_liquidations} 笔")


class FuturesFeed(Strategy):
    def __init__(self, executor, history, stop):
        super().__init__(StrategyConfig())
        self.executor = executor
        self.history = history
        self.stop_feed = stop
        self.last_mark = {s: monotonic() for s in SYMBOLS}
        self.received = set()
        self.closed_bars = {}
        self.types = {}

    def on_start(self):
        if not sync_clock(self.executor, self.history, self.clock.utc_now(), open_current=False,
                          subscribe=self._subscribe_market):
            self.stop_feed("history incomplete before subscriptions")
            return
        self.clock.set_timer("futures_paper_check", timedelta(seconds=5), callback=self._check)

    def _subscribe_market(self):
        for s in SYMBOLS:
            iid = InstrumentId.from_str(f"{s}-PERP.BINANCE")
            bar_type = BarType.from_str(f"{iid}-4-HOUR-LAST-EXTERNAL")
            kind = DataType(BinanceFuturesMarkPriceUpdate, metadata={"instrument_id": iid})
            self.types[s] = (bar_type, kind)
            self.subscribe_bars(bar_type, client_id=BINANCE)
            self.subscribe_data(kind, client_id=BINANCE)

    def on_data(self, data):
        if isinstance(data, BinanceFuturesMarkPriceUpdate):
            symbol = data.instrument_id.symbol.value.removesuffix("-PERP")
            stamp = pd.Timestamp(data.ts_event, unit="ns", tz="UTC")
            if symbol in self.last_mark and abs(self.clock.utc_now() - stamp) < pd.Timedelta(seconds=30):
                self.last_mark[symbol] = monotonic()
                if symbol not in self.received:
                    self.received.add(symbol)
                    self.log.info(f"{symbol} market stream ready, mark={data.mark}, indicative funding={data.funding_rate}")
                try:
                    self.executor.observe_mark(symbol, stamp, float(data.mark))
                except Exception as error:
                    self.stop_feed(f"mark journal: {error}")

    def on_bar(self, bar):
        symbol = bar.bar_type.instrument_id.symbol.value.removesuffix("-PERP")
        close = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC").ceil(INTERVAL)
        self.closed_bars[symbol] = close
        if len(self.closed_bars) == len(SYMBOLS) and min(self.closed_bars.values()) > self.executor.cursor:
            self._check(None)

    def _check(self, _event):
        try:
            sync_clock(self.executor, self.history, self.clock.utc_now())
            if monotonic() - min(self.last_mark.values()) > 45:
                self.stop_feed("stale mark stream")
        except Exception as exc:
            self.stop_feed(f"catch-up: {exc}")

    def on_stop(self):
        if self.types:
            self.clock.cancel_timer("futures_paper_check")
        for bar_type, kind in self.types.values():
            self.unsubscribe_bars(bar_type, client_id=BINANCE)
            self.unsubscribe_data(kind, client_id=BINANCE)


def run_live(path, duration):
    history = BinanceFuturesHistory()
    deadline = monotonic() + duration if duration else float("inf")
    delay = 2
    while monotonic() < deadline:
        journal = PaperJournal(path, SETTINGS)
        loop = None
        retry = []
        try:
            executor = PaperAccountExecutor(journal)
            now = pd.Timestamp.now(tz="UTC")
            initialize(executor, history, now)
            if not sync_clock(executor, history, now, open_current=False):
                raise RuntimeError(f"REST backlog incomplete at {executor.cursor}")
            print(f"USD-M catch-up complete through {executor.cursor}; connecting public streams", flush=True)
            ids = frozenset(InstrumentId.from_str(f"{s}-PERP.BINANCE") for s in SYMBOLS)
            loop = asyncio.new_event_loop()
            node = TradingNode(config=TradingNodeConfig(
                trader_id="QL-FUTURES-PAPER-001", cache=CacheConfig(bar_capacity=128, tick_capacity=64),
                logging=LoggingConfig(log_level="INFO", log_colors=False),
                exec_engine=LiveExecEngineConfig(reconciliation=False),
                data_clients={"BINANCE": BinanceDataClientConfig(account_type=BinanceAccountType.USDT_FUTURES,
                    instrument_provider=InstrumentProviderConfig(load_ids=ids))},
                timeout_connection=20, timeout_post_stop=1, timeout_disconnection=8,
            ), loop=loop)
            task = None

            def stop(reason=None):
                nonlocal task
                if reason:
                    retry.append(reason)
                if task is None:
                    task = loop.create_task(node.stop_async())

            node.add_data_client_factory("BINANCE", BinanceLiveDataClientFactory)
            feed = FuturesFeed(executor, history, stop)
            node.trader.add_strategy(feed)
            node.build()
            loop.call_later(30, lambda: None if feed.is_running else stop("startup timeout"))
            if duration:
                loop.call_later(max(0, deadline - monotonic()), stop)
            try:
                node.run(raise_exception=True)
            finally:
                if task is not None:
                    loop.run_until_complete(task)
                outstanding = asyncio.all_tasks(loop)
                for pending in outstanding:
                    pending.cancel()
                if outstanding:
                    loop.run_until_complete(asyncio.gather(*outstanding, return_exceptions=True))
                node.dispose()
            if not retry:
                return
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            retry.append(str(error))
        finally:
            if loop is not None and not loop.is_closed():
                loop.close()
            journal.close()
        if retry:
            print(f"USD-M paper reconnect in {delay}s ({retry[0]})", flush=True)
            sleep(min(delay, max(0, deadline - monotonic())))
            delay = min(delay * 2, 60)


def reconcile():
    folder = REPORTS_DIR / "paper_futures"
    folder.mkdir(parents=True, exist_ok=True)
    frozen = pd.read_csv(REPORTS_DIR / "futures" / "long_short_futures_cta_daily.csv")
    frozen_equity = pd.Series(frozen.equity.to_numpy(), index=pd.to_datetime(frozen.date, utc=True))
    frozen_fills = pd.read_csv(REPORTS_DIR / "futures" / "long_short_futures_cta_fills.csv")
    frozen_events = pd.read_csv(REPORTS_DIR / "futures" / "long_short_futures_cta_events.csv")
    first, last = frozen_equity.index[[0, -1]]
    end = last + pd.Timedelta(days=1)
    inputs = {s: frame.loc[(frame.index >= first) & (frame.index < end)] for s, frame in load_inputs().items()}
    reference, _ = run_variant(inputs, carry=False)
    rows = {s: {row.Index: SimpleNamespace(**row._asdict(), funding_mark=row.m_open)
                for row in frame.itertuples()} for s, frame in inputs.items()}
    index = inputs[SYMBOLS[0]].index
    journal = PaperJournal(":memory:", SETTINGS)
    try:
        class ArchiveSource:
            def fetch(self, first, last):
                return {s: {ts: rows[s][ts] for ts in pd.date_range(first, last, freq=INTERVAL)} for s in SYMBOLS}

        executor = PaperAccountExecutor(journal, index[0])
        if not sync_clock(executor, ArchiveSource(), index[-1] + INTERVAL, open_current=False):
            raise RuntimeError("Historical replay did not reach the final slot")
        nav = journal.db.execute("SELECT ts, equity FROM journal_nav ORDER BY ts").df()
        filled = journal.db.execute("""
            SELECT ts, symbol, substring(event, 6) AS event, qty AS paper_qty
            FROM journal_events WHERE starts_with(event, 'fill:') ORDER BY ts
        """).df()
        pnl = journal.db.execute("SELECT ts,amount FROM journal_events WHERE event='realized_pnl' ORDER BY ts").df()
        equity = pd.Series(nav.equity.to_numpy(), index=pd.to_datetime(nav.ts, utc=True)).loc[:reference.equity.index[-1]]
        paper = BacktestResult(equity, pd.DatetimeIndex(pd.to_datetime(filled.ts, utc=True)),
                               pd.Series(pnl.amount.to_numpy(), index=pd.to_datetime(pnl.ts, utc=True)))
        if not paper.daily.index.equals(frozen_equity.index):
            raise ValueError("Paper marks and the frozen reference do not share the same dates")
        error = (paper.daily / frozen_equity - 1).abs().max()
        fills_error = abs(len(paper.fills) / len(frozen_fills) - 1)
        legacy = frozen_events.loc[frozen_events["event"] != "funding"].rename(columns={"timestamp": "ts"}).copy()
        legacy["ts"] = pd.to_datetime(legacy["ts"], utc=True)
        legacy["frozen_qty"] = legacy["signed_futures_qty"].where(legacy["event"].eq("entry"), -legacy["signed_futures_qty"])
        filled["ts"] = pd.to_datetime(filled["ts"], utc=True)
        keys = ["ts", "symbol", "event"]
        matched = legacy[keys + ["frozen_qty"]].merge(filled, how="outer", on=keys, validate="one_to_one")
        quantities_match = matched[["frozen_qty", "paper_qty"]].notna().all().all() and (
            matched["frozen_qty"].sub(matched["paper_qty"]).abs().le(1e-9).all()
        )
        print(f"Frozen reconciliation: {len(paper.daily)} days, {len(paper.fills)} fills; "
              f"NAV error {error:.8%}, fill count error {fills_error:.8%}, signed quantities match={quantities_match}")
        matched.to_csv(folder / "fill_reconciliation.csv", index=False)
        pd.DataFrame({"frozen": frozen_equity, "paper": paper.daily}).to_csv(folder / "daily_reconciliation.csv", index_label="date")
        comparison({"frozen": reference, "paper_futures": paper}, CRYPTO_OOS_SPLIT, 365).to_csv(
            folder / "baseline_vs_new.csv", index=False,
        )
        if error >= .005 or fills_error >= .005 or not quantities_match:
            raise RuntimeError("Frozen reconciliation exceeds the NAV, fill count or signed quantity tolerance")
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PAPER_DB)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--duration-sec", type=int, default=0)
    mode.add_argument("--reconcile", action="store_true")
    mode.add_argument("--sync-once", action="store_true", help="REST 补账、检查强平、输出持仓后退出")
    args = parser.parse_args()
    if args.duration_sec < 0:
        parser.error("duration must be non-negative")
    if args.reconcile:
        reconcile()
    elif args.sync_once:
        print(format_summary(sync_once(args.db)))
    else:
        run_live(args.db, args.duration_sec)


if __name__ == "__main__":
    main()
