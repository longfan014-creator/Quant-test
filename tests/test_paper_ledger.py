from datetime import datetime, timedelta, timezone
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import duckdb

from quant_lab.paper_ledger import PaperLedger, PaperNotifier


class PaperLedgerTest(TestCase):
    def test_duplicate_fill_rolls_back_and_restart_restores_account(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.duckdb"
            settings = {"model": "test"}
            ledger = PaperLedger(path, settings, 100_000)
            timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)
            snapshot = {"cash": 99_989.99, "qty": {"BTC": 1}, "market": {"BTC": {"peak": 10}}}
            fill = ("BTC-1", "BTC", "BUY", 1, 10, 0.01)
            try:
                ledger.commit(snapshot, timestamp, 99_999.99, fill)
                ledger.commit(snapshot, timestamp - timedelta(minutes=1), 1)
                with self.assertRaises(duckdb.ConstraintException):
                    ledger.commit({"cash": 1}, timestamp, 1, fill)
            finally:
                ledger.close()
            restored = PaperLedger(path, settings, 100_000)
            try:
                self.assertEqual(restored.state, snapshot)
                self.assertEqual(restored.db.execute("SELECT count(*) FROM paper_fills").fetchone()[0], 1)
                self.assertEqual(restored.db.execute("SELECT count(*) FROM paper_orders").fetchone()[0], 1)
                self.assertEqual(restored.db.execute("SELECT equity_usdt FROM paper_nav").fetchone()[0], 99_999.99)
                key, _ = restored.oldest_alert()
                self.assertEqual(key, "fill:BTC-1")
                restored.mark_sent(key)
                self.assertIsNone(restored.oldest_alert())
            finally:
                restored.close()

    def test_push_payloads_and_api_error(self):
        with patch.dict(environ, {
            "QL_FEISHU_WEBHOOK": "https://example.invalid/feishu",
            "QL_TELEGRAM_BOT_TOKEN": "test-token",
            "QL_TELEGRAM_CHAT_ID": "test-chat",
        }, clear=True), patch("quant_lab.paper_ledger.requests.post") as post:
            post.side_effect = [Mock(ok=True, json=lambda: {"code": 0}), Mock(ok=True, json=lambda: {"ok": True})]
            notifier = PaperNotifier()
            notifier.send("Paper test")
            self.assertEqual(post.call_args_list[0].kwargs["json"]["content"]["text"], "Paper test")
            self.assertEqual(post.call_args_list[1].kwargs["json"]["chat_id"], "test-chat")
            post.side_effect = None
            post.return_value = Mock(ok=True, json=lambda: {"code": 90013})
            with self.assertRaises(RuntimeError):
                notifier.send("Paper test")
