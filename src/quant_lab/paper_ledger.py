"""Durable cash paper account and notification outbox for a single writer."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import requests


class PaperLedger:
    def __init__(self, path: Path, settings: dict, initial_cash: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect(str(path))
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS paper_state (
                account_id INTEGER PRIMARY KEY, settings JSON NOT NULL, snapshot JSON NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_orders (
                order_id VARCHAR PRIMARY KEY, ts TIMESTAMPTZ NOT NULL, symbol VARCHAR NOT NULL,
                side VARCHAR NOT NULL, quantity DOUBLE NOT NULL, status VARCHAR NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_fills (
                fill_id VARCHAR PRIMARY KEY, ts TIMESTAMPTZ NOT NULL, symbol VARCHAR NOT NULL, side VARCHAR NOT NULL,
                quantity DOUBLE NOT NULL, price DOUBLE NOT NULL, fee_usdt DOUBLE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_nav (
                day DATE PRIMARY KEY, ts TIMESTAMPTZ NOT NULL, equity_usdt DOUBLE NOT NULL, cash_usdt DOUBLE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_health (
                ts TIMESTAMPTZ NOT NULL, run_id VARCHAR NOT NULL, process_rss_bytes BIGINT NOT NULL,
                uptime_sec DOUBLE NOT NULL, healthy BOOLEAN NOT NULL, warmed INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_alerts (
                alert_id VARCHAR PRIMARY KEY, ts TIMESTAMPTZ NOT NULL, message VARCHAR NOT NULL,
                sent_at TIMESTAMPTZ
            );
        """)
        saved = self.db.execute("SELECT settings, snapshot FROM paper_state WHERE account_id = 1").fetchone()
        if saved is None:
            self.state = {"cash": initial_cash, "qty": {}, "market": {}}
            self.db.execute("INSERT INTO paper_state VALUES (1, ?, ?)", [json.dumps(settings), json.dumps(self.state)])
        else:
            if json.loads(saved[0]) != settings:
                self.close()
                raise ValueError("Paper DB account settings differ. Select the previous settings or another --db.")
            self.state = json.loads(saved[1])

    def commit(self, snapshot: dict, ts: datetime | None = None,
               equity: float | None = None, fill: tuple | None = None) -> None:
        self.db.execute("BEGIN TRANSACTION")
        try:
            self.db.execute("UPDATE paper_state SET snapshot = ? WHERE account_id = 1", [json.dumps(snapshot)])
            if fill is not None:
                order_id, symbol, side, quantity, px, fee = fill
                self.db.execute("INSERT INTO paper_orders VALUES (?, ?, ?, ?, ?, 'FILLED')",
                                [order_id, ts, symbol, side, quantity])
                self.db.execute("INSERT INTO paper_fills VALUES (?, ?, ?, ?, ?, ?, ?)",
                                [order_id, ts, symbol, side, quantity, px, fee])
                self.alert(f"fill:{order_id}", f"Paper {side} {quantity:g} {symbol} at {px:g} USDT", ts)
            if equity is not None:
                self.db.execute("""
                    INSERT INTO paper_nav VALUES (?, ?, ?, ?)
                    ON CONFLICT (day) DO UPDATE SET ts = excluded.ts, equity_usdt = excluded.equity_usdt,
                        cash_usdt = excluded.cash_usdt WHERE excluded.ts >= paper_nav.ts
                """, [ts.date(), ts, equity, snapshot["cash"]])
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise
        self.state = snapshot

    def alert(self, key: str, message: str, ts: datetime | None = None) -> None:
        self.db.execute("INSERT INTO paper_alerts VALUES (?, ?, ?, NULL) ON CONFLICT DO NOTHING",
                        [key, ts or datetime.now(timezone.utc), message])

    def oldest_alert(self):
        return self.db.execute(
            "SELECT alert_id, message FROM paper_alerts WHERE sent_at IS NULL ORDER BY ts, alert_id LIMIT 1",
        ).fetchone()

    def mark_sent(self, key: str) -> None:
        self.db.execute("UPDATE paper_alerts SET sent_at = now() WHERE alert_id = ?", [key])

    def close(self) -> None:
        self.db.close()


class PaperNotifier:
    """Read credentials only from the process environment. Retry from the durable outbox."""

    def __init__(self) -> None:
        self.feishu = os.getenv("QL_FEISHU_WEBHOOK")
        self.token = os.getenv("QL_TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("QL_TELEGRAM_CHAT_ID")

    @property
    def enabled(self) -> bool:
        return bool(self.feishu or (self.token and self.chat_id))

    def send(self, message: str) -> None:
        if self.feishu:
            response = requests.post(self.feishu, json={"msg_type": "text", "content": {"text": message}}, timeout=5)
            result = response.json()
            if not response.ok or result.get("code", result.get("StatusCode")) != 0:
                raise RuntimeError("Feishu delivery failed")
        if self.token and self.chat_id:
            response = requests.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json={"chat_id": self.chat_id, "text": message}, timeout=5,
            )
            if not response.ok or not response.json().get("ok"):
                raise RuntimeError("Telegram delivery failed")


@dataclass
class PaperBatch:
    key: str
    events: list[tuple] = field(default_factory=list)   # ts, symbol, event, qty, price, amount
    marks: list[tuple] = field(default_factory=list)    # ts, equity, free cash


class PaperJournal:
    """Commit a cursor, account snapshot, event batch and NAV in one transaction."""

    def __init__(self, path: Path | str, settings: dict):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect(str(path))
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS journal_state (id INTEGER PRIMARY KEY, settings JSON, snapshot JSON);
            CREATE TABLE IF NOT EXISTS journal_batches (batch VARCHAR PRIMARY KEY, committed_at TIMESTAMPTZ DEFAULT now());
            CREATE TABLE IF NOT EXISTS journal_events (
                batch VARCHAR, ordinal INTEGER, ts TIMESTAMPTZ, symbol VARCHAR, event VARCHAR,
                qty DOUBLE, price DOUBLE, amount DOUBLE, PRIMARY KEY (batch, ordinal)
            );
            CREATE TABLE IF NOT EXISTS journal_nav (ts TIMESTAMPTZ PRIMARY KEY, equity DOUBLE, cash DOUBLE);
            CREATE VIEW IF NOT EXISTS journal_daily_nav AS
                SELECT CAST(timezone('UTC', ts) AS DATE) AS day, ts, equity, cash
                FROM journal_nav
                QUALIFY row_number() OVER (PARTITION BY CAST(timezone('UTC', ts) AS DATE) ORDER BY ts DESC) = 1;
        """)
        record = self.db.execute("SELECT settings, snapshot FROM journal_state WHERE id=1").fetchone()
        if record is None:
            self.db.execute("INSERT INTO journal_state VALUES (1, ?, NULL)", [json.dumps(settings)])
            self.state = None
        else:
            if json.loads(record[0]) != settings:
                self.close()
                raise ValueError("Paper account settings differ from the journal")
            self.state = json.loads(record[1]) if record[1] else None

    def commit(self, snapshot, batches: list[PaperBatch]):
        if not batches:
            raise ValueError("A journal transaction needs at least one batch")
        keys = pd.DataFrame({"batch": [batch.key for batch in batches]})
        events = pd.DataFrame([(batch.key, i, *row) for batch in batches for i, row in enumerate(batch.events)],
                              columns=["batch", "ordinal", "ts", "symbol", "event", "qty", "price", "amount"])
        marks = pd.DataFrame([row for batch in batches for row in batch.marks], columns=["ts", "equity", "cash"])
        self.db.execute("BEGIN")
        try:
            self.db.execute("INSERT INTO journal_batches (batch) SELECT batch FROM keys")
            if not events.empty:
                self.db.execute("INSERT INTO journal_events SELECT * FROM events")
            if not marks.empty:
                self.db.execute("INSERT INTO journal_nav SELECT * FROM marks")
            self.db.execute("UPDATE journal_state SET snapshot=? WHERE id=1", [json.dumps(snapshot, allow_nan=False)])
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise
        self.state = snapshot

    def close(self):
        self.db.close()
