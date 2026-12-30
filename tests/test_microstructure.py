"""Offline API and render contracts. Never use the operator's cache."""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from quant_lab.web import microstructure as ms
from quant_lab.web.app import app, STATIC


def bars(end):
    return [[t, 100, 102, 99, 101, 3, t + ms.BAR_MS - 1]
            for t in range(end - 288*ms.BAR_MS, end, ms.BAR_MS)]


async def good(session, symbol, feed, cutoff):
    if feed == "profile":
        return bars(cutoff)
    end = cutoff // ms.FOUR_HOURS * ms.FOUR_HOURS
    return [{"symbol": symbol, "timestamp": end-(29-i)*ms.FOUR_HOURS,
             ms.FEEDS[feed][1]: 101+i} for i in range(30)]


class MicroTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ms, "CACHE", root))
        self.enterContext(patch.object(ms, "_memory", {}))
        self.enterContext(patch.object(ms, "_pending", {}))
        self.client = self.enterContext(TestClient(app))

    def get(self, symbol="BTCUSDT"):
        result = self.client.get("/api/crypto/microstructure", params={"symbol": symbol})
        self.assertEqual(result.status_code, 200)
        data = result.json()
        json.dumps(data, allow_nan=False)
        self.assertNotIn("secret-test", result.text)
        return data

    def test_profile_conserves_volume_and_handles_flat_market(self):
        rows = bars(500*ms.BAR_MS)
        rows[4][1:6] = [101]*4+[1000]
        vp = ms.volume_profile(rows)
        self.assertTrue(vp["estimated_from_15m_klines"])
        self.assertAlmostEqual(sum(b["volume"] for b in vp["bins"]), 287*3+1000)
        self.assertEqual(len(vp["bins"]), 40)
        self.assertLess(abs(vp["poc"]-101), 3/40)
        self.assertTrue(vp["val"] <= vp["poc"] <= vp["vah"])
        self.assertGreaterEqual(vp["value_area_fraction"], .70)
        for row in rows:
            row[1:5] = [100]*4
        self.assertEqual(ms.volume_profile(rows)["poc"], 100)
        rows[55] = rows[54]
        with self.assertRaises(ValueError):
            ms.volume_profile(rows)

    def test_empty_network_failure_and_unexpected_exception(self):
        with patch.object(ms, "fetch", side_effect=TimeoutError("secret-test")):
            snap = self.get()
            self.assertTrue(snap["degraded"])
            self.assertTrue(all(snap[k] is None for k in ms.FEEDS))
            self.assertIsNone(snap["oi_change_pct"])
        with patch.object(ms, "snapshot", side_effect=RuntimeError("secret-test")):
            self.assertTrue(self.get()["degraded"])
        self.assertEqual(self.client.get("/api/crypto/microstructure?symbol=UNKNOWN").status_code, 422)

    def test_coalescing_ttl_expiry_and_disk_fallback(self):
        async def concurrent():
            return await asyncio.gather(*(ms.snapshot("BTCUSDT") for _ in range(4)))

        with patch.object(ms, "fetch", side_effect=good) as fetch:
            original = asyncio.run(concurrent())[0]
            self.assertEqual(self.get(), original)
            self.assertEqual(fetch.await_count, 4)
            self.assertFalse(original["degraded"])
            self.assertAlmostEqual(original["oi_change_pct"], 100/129)
            self.assertEqual(ms.TTL, 60)
        with patch.object(ms, "fetch", side_effect=OSError("secret-test")):
            stamp, feeds = ms._memory["BTCUSDT"]
            ms._memory["BTCUSDT"] = stamp-61, feeds
            self.assertEqual(self.get()["sources"]["profile"]["status"], "cached")
            ms._memory.clear()
            snap = self.get()
            self.assertTrue(snap["degraded"])
            for key in ms.FEEDS:
                self.assertEqual(snap[key], original[key])
                self.assertEqual(snap["sources"][key]["status"], "cached")
            self.assertIsNone(self.get("ETHUSDT")["profile"])
            ms._memory.clear()
            (ms.CACHE / "BTCUSDT" / "profile.json").write_text("{")
            self.assertIsNone(self.get()["profile"])

    def test_partial_corruption_does_not_replace_last_good_feed(self):
        async def corrupt(*args):
            rows = await good(*args)
            if args[2] == "taker_ratio":
                rows[2]["buySellRatio"] = "NaN"
            if args[2] == "account_ratio":
                rows[2]["timestamp"] = rows[1]["timestamp"]
            return rows
        with patch.object(ms, "fetch", good):
            first = self.get()
        ms._memory.clear()
        with patch.object(ms, "fetch", corrupt):
            snap = self.get()
        self.assertEqual(snap["sources"]["open_interest"]["status"], "live")
        for key in ("taker_ratio", "account_ratio"):
            self.assertEqual(snap["sources"][key]["status"], "cached")
            self.assertEqual(snap[key], first[key])

    def test_radar_and_seller_render_contract(self):
        source = (STATIC / "app.js").read_text(encoding="utf8")
        self.assertIn("['排名','证券代码','机构净买卖额']", source)
        self.assertIn("ranks('机构净卖出',sells)", source)
        self.assertIn("days_remaining===0?(as_of===today?'今日调仓'", source)
        self.assertIn("['距止损',pct(p.stop_buffer)]", source)
        if not shutil.which("node"):
            return
        # Run the two actual templates with a fixed clock, omitting DOM and chart side effects.
        script = """
const view={}, stamp=()=>{}, chart=()=>{}, labels=()=>'', metrics=()=>'', money=()=>'', time=()=>'2026-11-30'
const table=(headers)=>headers.join('|'), up=0, down=0, amber=0, blue=0, teal=0
""" + source[source.index("function radar("):source.index("function journal(")] + """
radar({assets:[],series:[],as_of:'2026-11-30',days_remaining:0})
if (!view.innerHTML.includes('今日调仓')) throw Error('Missed rebalance day')
radar({assets:[],series:[],as_of:'2026-11-29',days_remaining:0})
if (view.innerHTML.includes('今日调仓')) throw Error('Stale date')
sentiment({pools:[],valuations:[],buys:[],sells:[]})
if (!view.innerHTML.split('机构净卖出 Top 10')[1].includes('排名|证券代码|机构净买卖额')) throw Error('Bad header')
"""
        subprocess.run(["node", "-"], input=script.encode("utf8"), check=True, timeout=10)
