"""Offline coverage for the daily USD-M chart cache and daily-brief integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from quant_lab.data import um_klines as um
from quant_lab.runners import daily_brief as brief

STEP_MS = 14_400_000


class PerpetualCacheTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root / "binance_um" / "klines"
        self.path = self.folder / um.CACHE
        self.now = pd.Timestamp("2026-12-01T09:00:00Z")
        self.start = "2026-12-01"
        self.requests = []
        self.price = 10.

    def get(self, endpoint, *, symbol, interval, startTime, endTime, limit):
        self.assertEqual((endpoint, interval), ("klines", "4h"))
        self.assertEqual(endTime + 1 - startTime, limit * STEP_MS)
        self.requests.append((symbol, startTime, limit))
        return [[t, "10", "12", "9", str(self.price), "500", t + STEP_MS - 1]
                for t in range(startTime, endTime, STEP_MS)]

    def sync(self, get=None):
        return um.sync(self.now, get or self.get, data_dir=self.root, start=self.start)

    def test_reloads_open_candle_and_repairs_gaps(self):
        self.sync()
        self.assertEqual(sorted(self.requests), [(s, 1796083200000, 3) for s in um.SYMBOLS])
        self.requests.clear()
        self.price = 11.
        self.sync()
        self.assertEqual([n for _, _, n in self.requests], [1]*3)
        frame, observed = um.load("BTCUSDT", self.root)
        self.assertEqual(frame.close.tolist(), [10, 10, 11])
        self.assertEqual(frame.closed.tolist(), [True, True, False])
        self.assertEqual(observed, self.now)
        saved = pd.read_parquet(self.path)
        saved.drop(index=0).to_parquet(self.path, index=False)
        self.now += um.STEP
        self.price = 12.
        self.sync()
        for symbol in um.SYMBOLS:
            frame, _ = um.load(symbol, self.root)
            self.assertTrue(frame.index.is_unique)
            self.assertEqual(frame.closed.tolist(), [True, True, True, False])
            self.assertEqual(frame.close.tolist(), [12 if symbol == "BTCUSDT" else 10, 10, 12, 12])

    def test_incomplete_or_malformed_response_keeps_previous_generation(self):
        self.sync()
        original = self.path.read_bytes()
        self.now += um.STEP
        for bad in ("truncated", "duplicate", "invalid", "nan"):
            def broken(*args, **kwargs):
                rows = self.get(*args, **kwargs)
                if kwargs["symbol"] == "ETHUSDT":
                    if bad == "truncated":
                        return rows[:-1]
                    if bad == "duplicate":
                        rows[1] = rows[0]
                    else:
                        rows[0][2] = "7" if bad == "invalid" else "nan"
                return rows

            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.sync(broken)
            self.assertEqual(self.path.read_bytes(), original)

    def test_archive_rollover_and_paging(self):
        with patch.object(um, "PAGE", 2):
            self.sync()
        self.assertEqual(sorted(n for _, _, n in self.requests), [1]*3+[2]*3)
        frame, _ = um.load("SOLUSDT", self.root)
        archive = frame[um.OHLCV].iloc[:2].copy()
        archive["close"] = 11.5
        archive.reset_index().to_parquet(self.folder / "SOLUSDT-4h-2026-12.parquet", index=False)
        frame, _ = um.load("SOLUSDT", self.root)
        self.assertEqual(frame.close.tolist(), [11.5, 11.5, 10])
        self.sync()
        frame, _ = um.load("SOLUSDT", self.root)
        self.assertEqual(frame.close.tolist(), [11.5, 11.5, 10])

    def test_daily_entry_and_isolated_refresh(self):
        with (patch.object(brief.um_klines, "sync", return_value="ok") as sync,
              patch.object(brief.futures, "sync_once") as account,
              patch.object(brief.futures, "format_summary"),
              patch.object(brief, "daily_etf") as etf,
              patch.object(brief, "exchange_rates") as fx,
              patch.object(brief, "render_card", return_value="ok"),
              patch.object(brief, "update_journal") as journal, patch("builtins.print")):
            with patch("sys.argv", ["ql-daily-brief", "--klines-only"]):
                brief.main()
            sync.assert_called_once()
            for fn in (account, etf, fx, journal):
                fn.assert_not_called()
            with patch("sys.argv", ["ql-daily-brief"]):
                brief.main()
                self.assertEqual(sync.call_count, 2)
                journal.assert_called_once()
                sync.side_effect = ValueError("incomplete")
                with self.assertRaises(SystemExit) as caught, patch("sys.stderr"):
                    brief.main()
                self.assertEqual(caught.exception.code, 1)
                self.assertEqual(journal.call_count, 2)
