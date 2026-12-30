"""No live commands, account writes, network or user journal edits."""
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import duckdb
from fastapi.testclient import TestClient

from quant_lab.web import actions, journal, queries
from quant_lab.web.app import app, scheduler


def brief(day):
    return (f"<!-- ql-daily-brief {day} -->\r\n### {day}\r\n自动内容  \r\n"
            f"<!-- /ql-daily-brief {day} -->\r\n\r\n"
            "- **执行与滑点感受**　旧内容\r\n- **心态与纪律打分**　__ / 5\r\n- **一句话复盘**　\r\n")


class DeskTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.path = self.root / "TRADING_JOURNAL.md"
        self.enterContext(patch.object(journal, "PATH", self.path))
        self.enterContext(patch.object(queries, "DATA_DIR", self.root))
        self.original = ("\ufeff前言\n" + brief("2026-12-15") + "\n" + brief("2026-12-16") + "尾注").encode()
        self.path.write_bytes(self.original)
        self.client = self.enterContext(TestClient(app))
        self.payload = dict(date="2026-12-15", execution_note="滑点 2 bps", discipline_score=4, summary="按计划执行")

    def post(self, **overrides):
        return self.client.post("/api/journal/review", json=self.payload | overrides)

    def test_effective_stop_for_long_and_short(self):
        for qty, channel, expected, source in [
            (1, 98, 98, "donchian"), (1, 90, 94, "atr"),
            (-1, 102, 102, "donchian"), (-1, 110, 106, "atr"),
            (1, 94, 94, "both"), (-1, 106, 106, "both"),
        ]:
            with self.subTest(qty=qty, channel=channel):
                # The last signal bar is excluded from the Donchian exit window.
                signal = {"close": 100, "ranges": [2]*20, "high": [110]*20 + [130],
                          "low": [90]*20 + [70]}
                signal["low" if qty > 0 else "high"][:20] = [channel]*20
                pos = {"qty": qty, "future_entry": 100, "peak": 100, "isolated_cash": 50}
                state = {"active": True, "sleeves": {"BTCUSDT": {"position": pos}},
                         "signals": {"BTCUSDT": signal}}
                result = queries.position(state, "BTCUSDT", None)
                self.assertEqual(result["trailing_stop"], 100-qty*6)
                self.assertEqual(result["donchian_stop"], channel)
                self.assertEqual(result["stop_source"], source)
                self.assertEqual(result["effective_stop"], expected)
                self.assertAlmostEqual(result["stop_buffer"], abs(100-expected)/100)

    def test_rebalance_countdown_and_pending_are_independent(self):
        from quant_lab.runners.etf_daily_signal import SYMBOLS
        pending = {"day": "2026-12-21", "orders": [["511010", 3300]]}
        with duckdb.connect(str(self.root / "etf_paper_ledger.duckdb")) as c:
            c.execute("create table journal_state(id int, snapshot json)")
            c.execute("insert into journal_state values (1,?)", [json.dumps({"pending":pending})])
            c.execute("create table journal_daily_nav(day date, equity double)")
        for count, expected in [(60,1), (61,0), (69,2), (70,1), (71,0), (72,9)]:
            with self.subTest(count=count):
                with duckdb.connect(str(self.root / "market.duckdb")) as c:
                    c.execute("""
                        create or replace table etf_daily as select unnest(?) as symbol, 'hfq' as adjust,
                          timestamptz '2026-10-12 15:00:00+08' + i*interval '1 day' as timestamp, 100+i as close
                          from range(?) t(i)
                    """, [list(SYMBOLS), count])
                data = self.client.get("/api/etf/radar").json()
                self.assertEqual(data["days_remaining"], expected)
                self.assertEqual(data["pending"], pending)

    def test_only_three_lines_change(self):
        self.assertEqual(self.post().status_code, 200)
        expected = (self.original.decode().replace("旧内容", "滑点 2 bps", 1).replace("__ / 5", "4 / 5", 1)
                    .replace("一句话复盘**　", "一句话复盘**　按计划执行", 1))
        self.assertEqual(self.path.read_bytes(), expected.encode())
        rows = self.client.get("/api/journal").json()["entries"]
        self.assertEqual([r["date"] for r in rows], ["2026-12-16", "2026-12-15"])
        self.assertIsNone(rows[0]["discipline_score"])
        self.assertEqual(self.payload, {k: rows[1][k] for k in self.payload})
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_invalid_review_cannot_change_journal(self):
        for bad in [dict(date="../other"), dict(path="../../file"), dict(date="2026-02-29"),
                    dict(summary="a\r\n# x"), dict(execution_note="<!-- ql-daily-brief 2026-12-15 -->"),
                    *(dict(discipline_score=i) for i in [0, 6, -1, 2.5, True, "4"])]:
            with self.subTest(bad=bad):
                self.assertEqual(self.post(**bad).status_code, 422)
        self.assertEqual(self.post(date="2026-12-01").status_code, 404)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_ambiguous_or_changed_file_is_not_overwritten(self):
        for raw in (self.original * 2, self.original.replace(b"__ / 5", b"??")):
            self.path.write_bytes(raw)
            self.assertEqual(self.post().status_code, 409)
            self.assertEqual(self.path.read_bytes(), raw)
        with patch.object(Path, "read_bytes", side_effect=[self.original, b"changed"]):
            self.assertEqual(self.post().status_code, 409)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_redaction_validation_and_local_origin(self):
        secret = "private+key/for-test"
        with patch.dict(os.environ, {actions.KEY: secret}):
            self.path.write_bytes(self.original + brief("2026-12-17").replace("旧内容", secret).encode())
            self.assertNotIn(secret, self.client.get("/api/journal").text)
            response = self.client.post("/api/actions/run", json={"action": secret})
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(secret, response.text)
            self.assertEqual(self.post(summary=secret).status_code, 422)
        self.assertEqual(self.client.post("/api/actions/run", json={"action": "daily_brief"},
                                          headers={"Origin": "http://other.example"}).status_code, 403)
        for url in ("/api/crypto/chart?symbol=..", "/api/crypto/chart?bars=2001", "/api/sentiment/hithink?days=0"):
            self.assertEqual(self.client.get(url).status_code, 422)

    def test_action_lock_command_and_bounded_output(self):
        ready, done = threading.Event(), threading.Event()
        secret = "sample-secret+abc"

        def lines():
            ready.set()
            done.wait(5)
            yield from (str(i) for i in range(60))
            yield secret + " " + actions.KEY + "=" + secret

        with patch.dict(os.environ, {actions.KEY: secret}), patch.object(actions.subprocess, "Popen") as popen:
            child = popen.return_value.__enter__.return_value
            child.stdout = lines()
            child.wait.return_value = 0
            start = self.client.post("/api/actions/run", json={"action": "etf_settle_open"})
            try:
                self.assertEqual(start.status_code, 202)
                self.assertTrue(ready.wait(2))
                self.assertEqual(self.client.post("/api/actions/run", json={"action": "daily_brief"}).status_code, 409)
                self.assertEqual(self.post().status_code, 409)
            finally:
                done.set()
            self.assertTrue(scheduler.writer.acquire(timeout=2))
            scheduler.writer.release()
            command = popen.call_args.args[0]
            self.assertEqual(Path(command[0]).stem, "ql-etf-signal")
            self.assertEqual(command[1:], ["--settle-open"])
            status = self.client.get("/api/actions/status")
            self.assertEqual(status.json()["status"], "success")
            self.assertEqual(len(status.json()["output"]), 50)
            self.assertNotIn(secret, status.text)
            self.assertNotIn(actions.KEY, status.text)

    def test_lock_retries_and_close_on_exception(self):
        db = MagicMock()
        error = duckdb.IOException("Could not set lock")
        with patch("duckdb.connect", side_effect=[error]*3+[db]) as connect, patch("time.sleep") as sleep:
            with self.assertRaises(ValueError), queries.reader("market"):
                raise ValueError
            self.assertEqual(sleep.call_args_list, [call(.1)]*3)
            self.assertEqual(connect.call_count, 4)
            self.assertTrue(all(c.kwargs["read_only"] for c in connect.call_args_list))
            db.close.assert_called_once()
        with patch("duckdb.connect", side_effect=error), patch("time.sleep"):
            self.assertEqual(self.client.get("/api/overview").status_code, 503)

    def test_local_assets(self):
        for name in ("", "static/app.js", "static/styles.css", "static/logo.svg",
                     "static/vendor/echarts.min.js", "static/vendor/lightweight-charts.standalone.production.js"):
            self.assertEqual(self.client.get("/"+name).status_code, 200)

    def test_nonfinite_values_and_flat_returns(self):
        with patch.object(queries, "overview", return_value={"x": [float("inf"), -float("inf"), float("nan")]}):
            self.assertEqual(self.client.get("/api/overview").json()["x"], [None]*3)
        values = {i: 100+i for i in range(35)}
        self.assertEqual(queries.correlation(values, dict.fromkeys(values, 1))["reason"], "收益无波动")
        self.assertAlmostEqual(queries.correlation(values, values)["value"], 1.)

    def test_failed_cli_does_not_echo_exception_or_leave_lock(self):
        task = actions.Scheduler()
        with patch.object(actions.subprocess, "Popen", side_effect=OSError("sensitive error")):
            self.assertTrue(task.start("daily_brief"))
            self.assertTrue(task.writer.acquire(timeout=2))
            task.writer.release()
        self.assertEqual(task.status()["status"], "error")
        self.assertNotIn("sensitive error", str(task.status()))

    def test_read_endpoints(self):
        from quant_lab.runners.etf_daily_signal import SYMBOLS
        for db in ("etf_paper_ledger", "paper_futures"):
            with duckdb.connect(str(self.root / (db + ".duckdb"))) as c:
                c.execute("""
                    create table journal_state(id int, snapshot json);
                    create table journal_nav as select
                      timestamptz '2026-12-14 00:00:00+08' + i * interval '1 day' ts,100+i equity from range(3) t(i);
                    create view journal_daily_nav as select cast(timezone('Asia/Shanghai',ts) as date) as day,
                        equity from journal_nav;
                    create table journal_events(event varchar, ts timestamptz, symbol varchar,
                        qty double, price double, amount double, ordinal int);
                """)
                c.execute("insert into journal_state values(1,?)", [json.dumps({
                    "sleeves": {"BTCUSDT": {"position": {"qty": -2, "future_entry": 100, "peak": 90,
                                                         "isolated_cash": 50}}},
                    "signals": {"BTCUSDT": {"close": 95, "ranges": [2]*20}}})])
        with duckdb.connect(str(self.root / "market.duckdb")) as c:
            c.execute("""
                create table crypto_ohlcv as select 'BTCUSDT' symbol,'4h' timeframe,
                    to_timestamp(i*14400) as timestamp, i as open,i+1 high,i-1 low,i as close,1 volume
                    from range(1,151) t(i);
                create table etf_daily as select unnest(?) as symbol, 'hfq' as adjust,
                    to_timestamp(1700000000+i*86400) as timestamp, 100+i as close from range(130) t(i)
            """, [list(SYMBOLS)])
        with duckdb.connect(str(self.root / "hithink_pit.duckdb")) as c:
            c.execute("""
                create table ths_runs as select current_date as session, 'complete' as state;
                create table ths_limit_pools as select current_date as session,'limit-down-pool' pool;
                create table ths_valuations as select current_date as session, -1.0::double pe_ttm, 3.0::double pb_mrq;
                create table ths_lhb_institution as select current_date as session,
                    'ABC' thscode,1 range_days,100000000.0::double org_net_value
            """)
        overview = self.client.get("/api/overview").json()
        self.assertIsNone(overview["correlation"]["value"])
        self.assertEqual(overview["correlation"]["days"], 2)
        # There are 150 spot bars in market.duckdb but no perpetuals yet.
        self.assertEqual(self.client.get("/api/crypto/chart").json()["candles"], [])
        folder = self.root / "binance_um" / "klines"
        folder.mkdir(parents=True)
        with duckdb.connect() as c:
            c.execute("""
                copy (select to_timestamp(i*14400) as timestamp, i as open,i+1 high,i-1 low,i as close,
                      1 volume from range(1,151) t(i)) to ? (format parquet)
            """, [str(folder / "BTCUSDT-4h-1970-01.parquet")])
        crypto = self.client.get("/api/crypto/chart?bars=5").json()
        self.assertTrue(all(r["source"] == "um" and r["closed"] for r in crypto["candles"]))
        self.assertEqual(len(crypto["candles"]), 5)
        self.assertEqual(crypto["candles"][-1]["donchian_entry_high"], 150)
        self.assertEqual(crypto["position"]["trailing_stop"], 96)
        self.assertAlmostEqual(crypto["position"]["est_liquidation_price"], 250/2.03)
        self.assertNotIn("entry_price", crypto["positions"]["ETHUSDT"])
        radar = self.client.get("/api/etf/radar").json()
        self.assertEqual(len(radar["series"]), 120)
        self.assertAlmostEqual(sum(a["weight"] for a in radar["assets"]), 1)
        pit = self.client.get("/api/sentiment/hithink").json()
        self.assertIsNone(pit["pools"][0]["seal_rate"])
        self.assertIsNone(pit["valuations"][0]["pe_ttm"])
        self.assertEqual(pit["buys"][0]["net"], 1)
        for path in self.root.glob("*.duckdb"):
            with duckdb.connect(str(path)) as db:
                self.assertEqual(db.execute("select 1").fetchone(), (1,))
