import json
from pathlib import Path
import tempfile
import unittest

import duckdb
import numpy as np

from quant_lab.data.execution_tape import load_tape, parse_book
from quant_lab.execution_replay import (
    Book, ExecutionConfig, HORIZON, MissingData, ParentOrder, Tape, Trade, lots, queue_fills,
)
from quant_lab.runners.execution_lab import child_comparison, paired_deltas, replay, split_analysis
from quant_lab.runners.record_execution import decode, flush, init_db

START = 60_000


def quote(t, *, mid=100., bid=500, ask=500, delay=12, levels=20):
    return Book(t, t + delay, t + 1, tuple((mid - 1 - i, bid) for i in range(levels)),
                tuple((mid + 1 + i, ask) for i in range(levels)))


def sample(*, trades=(), price=lambda t: 100., bid=500, ask=500):
    clock = range(START - 2000, START + HORIZON + 6000, 100)
    books = [quote(t, mid=price(t), bid=bid, ask=ask) for t in clock]
    five = [quote(t, mid=price(t), bid=bid, ask=ask, levels=5) for t in clock]
    prints = [Trade(START - 2000, 0, 99, 500, False), *trades,
              Trade(START + HORIZON + 6000, len(trades) + 1, 99, 500, False)]
    return Tape(five, books, prints)


class ExecutionTests(unittest.TestCase):
    def test_one_reference_conservation_and_sweep(self):
        metrics, orders, fills, audit = replay(sample(), ExecutionConfig())
        self.assertEqual(len(audit), 1)
        self.assertTrue(metrics.paired_complete.all())
        np.testing.assert_allclose(metrics.arrival_mid, 100)
        self.assertEqual(metrics.algorithm.tolist(), ["Taker", "TWAP", "OBI"])
        np.testing.assert_allclose(fills.groupby("algorithm").qty_btc.sum(), 5.)
        self.assertEqual(metrics.iloc[0].vwap, 105.5)
        self.assertAlmostEqual(metrics.iloc[0].shortfall_usdt, 27.5 + 527.5 * .0005)
        self.assertEqual(metrics.iloc[1].vwap, 101.)
        self.assertEqual(metrics.iloc[2].maker_btc, 0.)
        self.assertTrue((orders.venue_ms < START + HORIZON).all())
        np.testing.assert_allclose(metrics.shortfall_bps, metrics.fee_bps + metrics.timing_bps
                                   + metrics.spread_bps + metrics.sweep_bps + metrics.opportunity_bps)
        self.assertEqual(len(orders[orders.reason == "residual"]), 10)

    def test_queue_consumption_and_no_touch_fill(self):
        trade = lambda n, p, q: Trade(n, n, p, q, True)
        events = [trade(1, 100, 2000), trade(2, 99, 400), trade(3, 99, 300),
                  trade(4, 98, 100), trade(5, 99, 1000)]
        self.assertEqual([(t.uid, q) for t, q in queue_fills(events, 99, 500, 500)],
                         [(3, 200), (4, 100), (5, 200)])
        self.assertEqual(list(queue_fills(events[:2], 99, 500, 500)), [])

    def test_maker_partial_cancel_aggressor_side_and_markout(self):
        trades = [Trade(START + t, i + 1, 99, q, maker) for i, (t, q, maker) in enumerate([
            (50, 900, True), (60, 5000, False), (70, 0, True), (80, 700, True), (15050, 999, True)])]
        tape = sample(trades=trades, price=lambda t: 100. if t < START + 1000 else 97.)
        order = ParentOrder(tape, START, "OBI", ExecutionConfig())
        result = order.run()
        self.assertAlmostEqual(result["maker_btc"], .2)
        self.assertEqual(order.fills[0]["trade_id"], 4)
        self.assertAlmostEqual(order.fills[0]["adverse_5s"], .6)
        self.assertAlmostEqual(order.fills[0]["fee"], 99 * .2 * .0002)
        self.assertEqual(order.orders[1]["requested_btc"], .3)
        self.assertEqual(order.orders[1]["venue_ms"], START + 15350)
        self.assertTrue(result["complete"])

    def test_visible_book_delay_and_post_only_reject(self):
        tape = sample(price=lambda t: 100. if t < START else 97.)
        self.assertEqual(tape.at(START, client=True).mid, 100.)
        self.assertEqual(tape.at(START).mid, 97.)
        order = ParentOrder(tape, START, "OBI", ExecutionConfig())
        order.run()
        self.assertEqual(order.orders[0]["result"], "post_only_reject")
        self.assertEqual(order.orders[1]["venue_ms"], START + 350)
        self.assertEqual(order.fills[0]["liquidity"], "taker")
        self.assertEqual(order.fills[0]["price"], 98.)

    def test_obi_crosses_when_bids_dominate(self):
        tape = sample(bid=2000)
        order = ParentOrder(tape, START, "OBI", ExecutionConfig())
        order.run()
        self.assertTrue(all(r["reason"] == "obi_cross" for r in order.orders))
        self.assertEqual(len(order.orders), 10)

    def test_same_time_child_costs_reconcile_to_parent(self):
        tape = sample(trades=[Trade(START + 101, 1, 99, 800, True)],
                      price=lambda t: 100. if t < START + 1000 else 98.)
        metrics, orders, fills, _ = replay(tape, ExecutionConfig())
        pairs = child_comparison(orders, fills, {1})
        self.assertEqual(len(pairs), 10)
        self.assertEqual(pairs.action.iloc[0], "passive_fill")
        self.assertAlmostEqual(pairs.maker_btc.iloc[0], .3)
        amounts = metrics.set_index("algorithm").shortfall_bps
        self.assertAlmostEqual(pairs.is_delta_bps.mean(), amounts["OBI"] - amounts["TWAP"])
        self.assertTrue(child_comparison(orders, fills, set()).empty)

    def test_incomplete_sweep_is_marked_at_deadline(self):
        tape = sample(ask=100, price=lambda t: 100. if t < START + 100_000 else 105.)
        metrics, _, fills, audit = replay(tape, ExecutionConfig())
        self.assertEqual(audit.status.iloc[0], "partial")
        self.assertFalse(metrics.paired_complete.any())
        row = metrics.iloc[0]
        self.assertEqual(row.unfilled_btc, 3.)
        self.assertEqual(row.opportunity_bps, 300.)
        self.assertEqual(len(fills[fills.algorithm == "Taker"]), 20)
        split = split_analysis(metrics, fills, paired_deltas(metrics), ExecutionConfig())
        self.assertEqual(split.iloc[0].windows, 1)
        self.assertEqual(split.iloc[0].tied, 1)
        self.assertTrue(np.isnan(split.iloc[0].maker_discount_breakeven_bps))

    def test_maker_discount_threshold_reprices_the_same_fills(self):
        tape = sample(trades=[Trade(START + 100, 1, 99, 1000, True)])
        cfg = ExecutionConfig()
        metrics, _, fills, _ = replay(tape, cfg)
        split = split_analysis(metrics, fills, paired_deltas(metrics), cfg)
        discount = split.iloc[0].maker_discount_breakeven_bps
        repriced, *_ = replay(tape, ExecutionConfig(maker_bps=cfg.taker_bps - discount))
        self.assertAlmostEqual(paired_deltas(repriced).iloc[0].obi_minus_twap_shortfall_bps, 0.)

    def test_gap_rejection(self):
        tape = sample()
        with self.assertRaises(MissingData):
            Tape(tape.client, tape.books[0:12] + tape.books[40:], tape.trades).validate(START)
        changed = [tape.trades[0], Trade(START + 500, 23, 99, 1, True), tape.trades[-1]]
        with self.assertRaises(MissingData):
            Tape(tape.client, tape.books, changed).validate(START)
        with self.assertRaises(ValueError):
            ExecutionConfig(quantity=5001)
        with self.assertRaises(ValueError):
            lots(.0011)


class CaptureTests(unittest.TestCase):
    def test_new_writer_recovers_only_incomplete_capture(self):
        with duckdb.connect() as con:
            init_db(con)
            con.execute("""INSERT INTO captures VALUES
                ('aborted',1,7200,120,121,'recording'), ('done',2,7200,7200,7202,'complete')""")
            init_db(con)
            self.assertEqual(con.execute("SELECT state, active_seconds FROM captures ORDER BY run_id").fetchall(),
                             [("interrupted", 120.), ("complete", 7200.)])

    def test_duckdb_deduplication_views_and_normal_quantity(self):
        base = dict(s="BTCUSDT", T=10000, E=10001, st=1)
        trade = dict(**base, e="aggTrade", m=True, a=8, p="100", q="1", nq=".3", f=1, l=2)
        rows = [decode(json.dumps(trade), 10003500000)]
        for levels in (5, 20):
            book = dict(**base, e="depthUpdate", u=19, pu=15,
                        b=[[str(99 - i), "1"] for i in range(levels)],
                        a=[[str(101 + i), "2"] for i in range(levels)])
            packet = dict(stream=f"btcusdt@depth{levels}@100ms", data=book)
            rows.append(decode(json.dumps(packet), 10003500000))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.duckdb"
            with duckdb.connect(str(path)) as con:
                init_db(con)
                con.execute("INSERT INTO captures VALUES ('a',1,120,0,1,'recording')")
                for _ in range(2):
                    flush(con, "a", rows, [], 120, "complete")
                self.assertEqual(con.execute("SELECT count(*) FROM market_events").fetchone()[0], 3)
                self.assertEqual(con.execute("SELECT normal_qty FROM agg_trades").fetchone()[0], .3)
                self.assertEqual(con.execute("SELECT count(*) FROM book_snapshots").fetchone()[0], 2)
            tape, info = load_tape(path)
        self.assertEqual(tape.client_times[0], 10004)
        self.assertEqual(tape.trades[0].normal, 300)
        self.assertEqual(info["ignored_qty_btc"], .7)
        with self.assertRaises(ValueError):
            parse_book({"b": [[101, 1]], "a": [[99, 1]]}, 1, 1, 1, 1)
