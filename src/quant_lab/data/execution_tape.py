"""Read the recording, preserving exchange matching times and local dissemination times."""

from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np

from quant_lab.execution_replay import Book, Trade, Tape, lots


def parse_book(data, levels, uid, timestamp, available):
    bids, asks = (tuple((float(p), lots(q)) for p, q in data[key]) for key in ("b", "a"))
    if (len(bids) != levels or len(asks) != levels
            or any(q <= 0 or not math.isfinite(p) or p <= 0 for side in (bids, asks) for p, q in side)
            or bids[0][0] >= asks[0][0]
            or any(a[0] <= b[0] for a, b in zip(bids, bids[1:]))
            or any(a[0] >= b[0] for a, b in zip(asks, asks[1:]))):
        raise ValueError(f"Malformed {levels}-level book {uid}")
    return Book(timestamp, available, uid, bids, asks)


def load_tape(path: Path, run_id=None):
    preview = path.suffix == ".parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    con = duckdb.connect() if preview else duckdb.connect(str(path), read_only=True)
    try:
        if preview:
            con.read_parquet(str(path)).create_view("market_events")
            run_id = con.execute("SELECT DISTINCT run_id FROM market_events").fetchone()[0]
            info = dict(run_id=run_id, state="preview", errors=0)
        else:
            row = con.execute("""
                SELECT run_id, state, active_seconds, target_seconds FROM captures
                WHERE (run_id=? OR (? IS NULL AND state='complete')) ORDER BY started_ms DESC LIMIT 1
            """, [run_id, run_id]).fetchone()
            if not row:
                raise ValueError("No finished run. Use --run-id to inspect a specific interrupted run.")
            run_id, state, seconds, target = row
            errors = con.execute("SELECT count(*) FROM stream_errors WHERE run_id=?", [run_id]).fetchone()[0]
            info = dict(run_id=run_id, state=state, errors=errors, active_seconds=seconds, target_seconds=target)
        data = con.execute("""
            SELECT stream, uid, trade_ms, event_ms, received_ns, payload
            FROM market_events WHERE run_id=?
        """, [run_id])
        five, twenty, trades = [], [], []
        latencies = {s: [] for s in ("aggTrade", "depth5", "depth20")}
        missing_normal, excluded = 0, 0
        while rows := data.fetchmany(4096):
            for stream, uid, t, event, received, body in rows:
                item = json.loads(body)
                local = (received + 999999) // 1000000
                available = max(t, event, local)
                latencies[stream].append(local - event)
                if stream == "aggTrade":
                    missing_normal += int(item.get("nq") is None)
                    normal = lots(item.get("nq") or 0)
                    quantity = lots(item["q"])
                    price = float(item["p"])
                    if (not 0 <= normal <= quantity or not 0 < price < math.inf
                            or not isinstance(item["m"], bool)):
                        raise ValueError(f"Malformed trade {uid}")
                    excluded += quantity - normal
                    trades.append(Trade(t, uid, price, normal, item["m"]))
                elif stream == "depth5":
                    five.append(parse_book(item, 5, uid, t, available))
                elif stream == "depth20":
                    twenty.append(parse_book(item, 20, uid, t, available))
                else:
                    raise ValueError(f"Unknown stream {stream}")
    finally:
        con.close()
    tape = Tape(five, twenty, trades)
    info.update(start_ms=tape.start, end_ms=tape.end, span_seconds=(tape.end - tape.start) / 1000,
                missing_normal_qty=missing_normal, ignored_qty_btc=excluded / 1000, gaps=len(tape.gaps))
    for name, latency in latencies.items():
        info[name] = {"rows": len(latency), "local_minus_event_p50_ms": float(np.median(latency)),
                      "local_minus_event_p99_ms": float(np.percentile(latency, 99))}
    return tape, info
