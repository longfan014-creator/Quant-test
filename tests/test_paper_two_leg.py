import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import duckdb
import pandas as pd

from quant_lab.config import ETF_UNIVERSE
from quant_lab.data.store import MarketStore
from quant_lab.paper_ledger import PaperJournal
from quant_lab.runners.paper_futures import SETTINGS, SYMBOLS, PaperAccountExecutor, sync_clock
from quant_lab.runners.futures_lab import INTERVAL, Position


class TwoLegPaperTest(TestCase):
    def test_sleep_restart_settles_three_slots_and_resubscribes_once(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "futures.duckdb"
            first = pd.Timestamp("2025-01-01 04:00", tz="UTC")
            dates = pd.date_range(first, periods=3, freq=INTERVAL)
            end = first + 3 * INTERVAL
            tape = {s: {ts: SimpleNamespace(f_open=100., f_high=105., f_low=99., f_close=100.,
                        m_open=100., m_high=105., m_low=40. if i == 2 and s == SYMBOLS[0] else 99.,
                        m_close=100., rate=.002 if i == 1 else float("nan"), funding_mark=100.)
                        for i, ts in enumerate(dates)} for s in SYMBOLS}
            source = Mock()
            source.fetch.return_value = tape
            ledger = PaperJournal(path, SETTINGS)
            before = PaperAccountExecutor(ledger, first)
            book = before.sleeves[SYMBOLS[0]]
            book.cash -= 500
            book.position = Position(10, 100, 500, 500, peak=100)
            before.open_slot(first, {s: tape[s][first] for s in SYMBOLS})
            before.flush()
            ledger.close()

            ledger = PaperJournal(path, SETTINGS)
            try:
                engine = PaperAccountExecutor(ledger)
                resume = Mock(side_effect=lambda: self.assertEqual(engine.cursor, end))
                incomplete = {s: dict(rows) for s, rows in tape.items()}
                del incomplete[SYMBOLS[-1]][dates[1]]
                source.fetch.return_value = incomplete
                self.assertFalse(sync_clock(engine, source, end, open_current=False, subscribe=resume))
                resume.assert_not_called()
                source.fetch.return_value = tape
                self.assertTrue(sync_clock(engine, source, end, open_current=False, subscribe=resume))
                resume.assert_called_once()
                self.assertIsNone(engine.sleeves[SYMBOLS[0]].position)
                self.assertAlmostEqual(engine.sleeves[SYMBOLS[0]].cash, SETTINGS["usd"] / 3 - 500)
                self.assertEqual(ledger.db.execute("SELECT count(*) FROM journal_nav").fetchone()[0], 3)
                self.assertEqual(ledger.db.execute("SELECT sum(amount) FROM journal_events WHERE event='funding'").fetchone()[0], -2)
                self.assertEqual(ledger.db.execute("SELECT count(*) FROM journal_events WHERE event='fill:liquidation'").fetchone()[0], 1)
                self.assertEqual(ledger.db.execute("SELECT count(*) FROM journal_batches").fetchone()[0], 6)
            finally:
                ledger.close()
            ledger = PaperJournal(path, SETTINGS)
            try:
                same = PaperAccountExecutor(ledger)
                self.assertTrue(sync_clock(same, source, end, open_current=False))
                self.assertEqual(ledger.db.execute("SELECT count(*) FROM journal_batches").fetchone()[0], 6)
            finally:
                ledger.close()

    def test_etf_cli_lots_next_open_duplicate_and_split_gate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            market, account, broken = root / "market.duckdb", root / "account.duckdb", root / "broken.duckdb"
            dates = pd.bdate_range("2019-01-02", periods=62, tz="Asia/Shanghai") + pd.Timedelta(hours=15)
            rows = []
            for i, asset in enumerate(ETF_UNIVERSE):
                for k, stamp in enumerate(dates):
                    px = 1 + (0.01 if i < 2 else -0.002) * k
                    for adjust in ("raw", "hfq"):
                        rows.append((asset.code, asset.exchange, adjust, stamp, px, px, px, px, 10000, 10000))
            data = pd.DataFrame(rows, columns=["symbol", "exchange", "adjust", "timestamp", "open",
                                              "high", "low", "close", "volume", "amount"])
            store = MarketStore(market)
            store.upsert_etf(data)
            store.close()

            def cli(day, path, *flags):
                return subprocess.run(
                    [sys.executable, "-m", "quant_lab.runners.etf_daily_signal", "--offline", "--as-of", str(day.date()),
                     "--db", str(path), "--market-db", str(market), *flags], capture_output=True, encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=15,
                )

            start = monotonic()
            signal = cli(dates[-2], account)
            elapsed = monotonic() - start
            self.assertEqual(signal.returncode, 0, signal.stderr)
            self.assertLess(elapsed, 10)
            self.assertIn("买入", signal.stdout)
            print(f"ETF rebalance CLI: {elapsed:.3f}s")
            for _ in range(2):
                settled = cli(dates[-1], account, "--settle-open")
                self.assertEqual(settled.returncode, 0, settled.stderr)
            with duckdb.connect(str(account), read_only=True) as db:
                executed = db.execute("SELECT qty,price FROM journal_events WHERE event='fill:open' ORDER BY symbol").fetchall()
                self.assertEqual(len(executed), 2)
                self.assertTrue(all(qty % 100 == 0 and abs(px - 1.61) < 1e-12 for qty, px in executed))
                self.assertEqual(db.execute("SELECT count(*) FROM journal_nav").fetchone()[0], 2)
            store = MarketStore(market)
            injected = data[(data["timestamp"] == dates[-2]) & data["symbol"].eq("510300") & data["adjust"].eq("hfq")].copy()
            injected[["open", "high", "low", "close"]] *= .2
            store.upsert_etf(injected)
            store.close()
            blocked = cli(dates[-2], broken)
            self.assertEqual(blocked.returncode, 2, blocked.stderr)
            self.assertIn("21%", blocked.stderr)
            with duckdb.connect(str(broken), read_only=True) as db:
                self.assertEqual(db.execute("SELECT event FROM journal_events").fetchall(), [("gate_block",)])
