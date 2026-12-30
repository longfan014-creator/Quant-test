from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import duckdb
import pandas as pd

from quant_lab.paper_ledger import PaperBatch, PaperJournal
from quant_lab.runners import daily_brief as brief
from quant_lab.runners import hithink_collect as collect
from quant_lab.runners import paper_futures as futures
from quant_lab.runners.futures_lab import Position


class DailyBriefTest(TestCase):
    def test_current_extreme_liquidates_once_without_finalizing_the_open_bar(self):
        slot = pd.Timestamp("2026-12-14T00:00:00Z")
        now = slot + pd.Timedelta(minutes=45)
        tape = {symbol: {slot: SimpleNamespace(f_open=100., m_open=100., m_high=102., m_low=40.,
                                                m_close=100., funding_mark=100., rate=.002)}
                for symbol in futures.SYMBOLS}
        history = Mock()
        history.fetch.return_value = tape
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.duckdb"
            journal = PaperJournal(path, futures.SETTINGS)
            engine = futures.PaperAccountExecutor(journal, slot)
            symbol = futures.SYMBOLS[0]
            engine.sleeves[symbol].cash -= 500
            engine.sleeves[symbol].position = Position(10, 100, 500, 500, peak=100)
            journal.commit(engine.snapshot(), [PaperBatch("bootstrap")])
            journal.close()
            first = futures.sync_once(path, history=history, now=now)
            second = futures.sync_once(path, history=history, now=now)
            self.assertEqual((first.replay_liquidations, second.replay_liquidations), (1, 0))
            self.assertEqual(second.funding, -2.)
            self.assertEqual(second.liquidations, 1)
            self.assertEqual(second.positions[symbol], 0)
            self.assertAlmostEqual(second.equity, 99500.)
            with duckdb.connect(str(path), read_only=True) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM journal_nav").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT count(*) FROM journal_events WHERE event='funding'").fetchone()[0], 1)

    def test_journal_rollup_uses_prior_fx_and_preserves_handwritten_text(self):
        now = pd.Timestamp("2026-12-14T15:20:00+08:00")
        crypto = futures.FuturesSummary(now, 110., 100., {"BTCUSDT": -1.}, -1., 0, 4, 0, 4)
        funds = brief.etf.EtfSummary("2026-12-14", 505., 500., {}, {}, [], False)
        fx = brief.ExchangeRates(7., 6., now.date(), date(2026, 12, 11))
        card = brief.render_card(now, crypto, funds, fx)
        self.assertIn("1,275.00 元", card)
        self.assertIn("+175.00 元", card)
        self.assertIn("汇兑 +100.00 元", card)
        self.assertIn("BTC -1", card)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.md"
            path.write_bytes("原始内容\r\n".encode())
            brief.update_journal(path, now.date(), card)
            path.write_bytes(path.read_bytes().replace(b"__ / 5", b"4 / 5"))
            brief.update_journal(path, now.date(), card.replace("BTC -1", "BTC -2"))
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("组合净值"), 1)
            self.assertTrue(text.startswith("原始内容"))
            self.assertIn("4 / 5", text)
            self.assertIn("BTC -2", text)

    @patch.object(brief, "market_get")
    def test_fx_uses_last_two_relevant_dates_and_no_future_rate(self, get):
        get.return_value.content = b"""<Cube>
            <Cube time="2026-12-15"><Cube currency="USD" rate="1"/><Cube currency="CNY" rate="99"/></Cube>
            <Cube time="2026-12-14"><Cube currency="USD" rate="2"/><Cube currency="CNY" rate="14"/></Cube>
            <Cube time="2026-12-11"><Cube currency="USD" rate="2"/><Cube currency="CNY" rate="12"/></Cube>
        </Cube>"""
        rates = brief.exchange_rates(date(2026, 12, 14))
        self.assertEqual((rates.current, rates.previous), (7., 6.))
        weekend = brief.exchange_rates(date(2026, 12, 13))
        self.assertEqual((weekend.current, weekend.previous), (6., 6.))


class HithinkCollectionTest(TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.db.execute(collect.SCHEMA)
        self.day = date(2026, 12, 14)
        self.seen = pd.Timestamp("2026-12-14T07:15:04.123456Z")
        self.source_ms = int(pd.Timestamp("2026-12-14T07:01:00Z").timestamp() * 1000)

    @patch.object(collect, "request")
    def test_valuation_partial_retry_only_requests_missing_and_keeps_first_seen(self, request):
        codes = ["000001.SZ", "600519.SH"]
        directory = {"item": [{"thscode": s} for s in codes]}
        def valuation(code):
            item = {"thscode": code, **dict.fromkeys(collect.METRICS, 2.)}
            item["pb_mrq"] = None
            return {"timestamp": self.source_ms, "total": 1, "item": [item]}

        request.side_effect = [(directory, self.seen), (valuation(codes[0]), self.seen),
                               (valuation(codes[1]), self.seen + pd.Timedelta(minutes=10))]
        self.assertFalse(collect.collect(self.db, self.day, (collect.VALUATION,)))
        self.assertTrue(collect.collect(self.db, self.day, (collect.VALUATION,)))
        self.assertTrue(collect.collect(self.db, self.day, (collect.VALUATION,)))
        self.assertEqual(request.call_count, 3)
        self.assertEqual(request.call_args.kwargs["thscodes"], codes[1])
        rows = self.db.execute("SELECT thscode, pb_mrq, available_at FROM ths_valuations ORDER BY thscode").fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], (codes[0], None, self.seen))

    @patch.object(collect, "request")
    def test_pool_rejects_incomplete_pages_and_stale_dates(self, request):
        data = {"timestamp": self.source_ms, "pagination": {"page": 1, "pages": 1, "size": 200, "total": 2},
                "item": [{"thscode": "000001.SZ"}]}
        request.return_value = data, self.seen
        resource = (collect.POOL_RESOURCES[0],)
        self.assertFalse(collect.collect(self.db, self.day, resource))
        data["pagination"]["total"] = 1
        data["timestamp"] -= 86_400_000
        self.assertFalse(collect.collect(self.db, self.day, resource))
        self.assertEqual(self.db.execute("SELECT count(*) FROM ths_limit_pools").fetchone()[0], 0)
        data["timestamp"] = self.source_ms
        self.assertTrue(collect.collect(self.db, self.day, resource))
        self.assertEqual(self.db.execute("SELECT count(*) FROM ths_limit_pools").fetchone()[0], 1)

    @patch.object(collect, "request")
    def test_delayed_board_retains_actual_receipt_and_separates_one_and_three_day_windows(self, request):
        code = "000001.SZ"
        board = {"trade_date": str(self.day), "board_type": "org", "stock_count": 1, "count": 2,
                 "stock_items": [{"thscode": code, "range_days": n} for n in (1, 3)]}
        detail = {"trade_date": str(self.day), "thscode": code, "item": [
            {"range_days": n, "start_date": str(self.day) if n == 1 else "2026-12-10", "end_date": str(self.day),
             **dict.fromkeys(collect.ORG, 1)} for n in (1, 3)]}
        later = self.seen + pd.Timedelta(days=1)
        request.side_effect = [collect.HithinkAPIError("provider_error", 200, 3002),
                               (board, later), (detail, later)]
        self.assertFalse(collect.collect(self.db, self.day, (collect.MARKET_LHB,)))
        self.assertTrue(collect.retry_boards(self.db, later.date()))
        rows = self.db.execute("SELECT range_days,available_at FROM ths_lhb_institution ORDER BY 1").fetchall()
        self.assertEqual(rows, [(1, later), (3, later)])
