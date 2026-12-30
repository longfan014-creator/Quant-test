"""Record public USD-M BTCUSDT streams, without exchange credentials or order APIs."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

import aiohttp
import duckdb
import pyarrow as pa

from quant_lab.config import DATA_DIR

DATABASE = DATA_DIR / "btcusdt_execution.duckdb"
HOST = "wss://fstream.binance.com"
STREAMS = {
    "trade": "/market/ws/btcusdt@aggTrade",
    "books": "/public/stream?streams=btcusdt@depth5@100ms/btcusdt@depth20@100ms",
}
NAMES = ("aggTrade", "depth5", "depth20")


def decode(text, received_ns):
    packet = json.loads(text)
    data = packet.get("data", packet)
    if data["s"] != "BTCUSDT" or int(data.get("st", 1)) != 1:
        raise ValueError("Unexpected symbol or market")
    if data["e"] == "aggTrade":
        stream, uid = "aggTrade", data["a"]
    else:
        stream = packet["stream"].split("@")[1]
        if stream not in NAMES[1:] or data["e"] != "depthUpdate":
            raise ValueError("Unexpected book stream")
        uid = data["u"]
    return dict(stream=stream, uid=int(uid), trade_ms=int(data["T"]), event_ms=int(data["E"]),
                received_ns=received_ns, payload=json.dumps(data, separators=(",", ":")))


def init_db(con):
    con.execute("""
        CREATE TABLE IF NOT EXISTS captures (
            run_id VARCHAR PRIMARY KEY, started_ms BIGINT, target_seconds INTEGER,
            active_seconds DOUBLE, updated_ms BIGINT, state VARCHAR);
        CREATE TABLE IF NOT EXISTS market_events (
            run_id VARCHAR, stream VARCHAR, uid BIGINT, trade_ms BIGINT, event_ms BIGINT,
            received_ns BIGINT, payload VARCHAR, PRIMARY KEY(run_id, stream, uid));
        CREATE TABLE IF NOT EXISTS stream_errors (
            run_id VARCHAR, received_ms BIGINT, channel VARCHAR, reason VARCHAR);
        -- Only the process holding DuckDB's exclusive writer lock can reach here.
        UPDATE captures SET state='interrupted' WHERE state='recording';
        CREATE OR REPLACE VIEW agg_trades AS SELECT run_id, uid AS agg_id, trade_ms,
            event_ms, received_ns, (payload->>'p')::DOUBLE AS price,
            (payload->>'q')::DOUBLE AS qty, (payload->>'nq')::DOUBLE AS normal_qty,
            (payload->>'m')::BOOLEAN AS buyer_maker, (payload->>'f')::BIGINT AS first_id,
            (payload->>'l')::BIGINT AS last_id FROM market_events WHERE stream='aggTrade';
        CREATE OR REPLACE VIEW book_snapshots AS SELECT run_id, stream, uid AS update_id,
            trade_ms, event_ms, received_ns, (payload->>'pu')::BIGINT AS previous_id,
            (payload->'b')::DOUBLE[][] AS bids, (payload->'a')::DOUBLE[][] AS asks
            FROM market_events WHERE stream IN ('depth5','depth20');
    """)


def flush(con, run_id, rows, errors, seconds, state):
    con.execute("BEGIN")
    try:
        if rows:
            con.register("batch", pa.Table.from_pylist(rows))
            con.execute("INSERT OR IGNORE INTO market_events SELECT ?, * FROM batch", [run_id])
            con.unregister("batch")
        if errors:
            con.executemany("INSERT INTO stream_errors VALUES (?,?,?,?)", [(run_id, *e) for e in errors])
        con.execute("UPDATE captures SET active_seconds=?,updated_ms=?,state=? WHERE run_id=?",
                    [seconds, time.time_ns() // 1_000_000, state, run_id])
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


async def listen(session, channel, queue, errors):
    delay = 1
    while True:
        try:
            async with session.ws_connect(HOST + STREAMS[channel], heartbeat=25) as ws:
                while True:
                    message = await asyncio.wait_for(ws.receive(), timeout=15)
                    received = time.time_ns()
                    if message.type != aiohttp.WSMsgType.TEXT:
                        raise ConnectionError("feed closed")
                    await queue.put(decode(message.data, received))
                    delay = 1
        except (aiohttp.ClientError, TimeoutError, ConnectionError, ValueError, KeyError) as exc:
            reason = type(exc).__name__
            errors.append((time.time_ns() // 1_000_000, channel, reason))
            print(f"{channel}: {reason}, reconnecting in {delay}s", flush=True)
            await asyncio.sleep(delay)
            delay = min(30, delay * 2)


async def record(path, seconds, preview=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    con = duckdb.connect(str(path))
    init_db(con)
    con.execute("INSERT INTO captures VALUES (?,?,?,0,?,'recording')",
                [run_id, int(started * 1000), seconds, int(started * 1000)])
    status = path.with_suffix(".status.json")
    counts = dict.fromkeys(NAMES, 0)
    latest = dict.fromkeys(NAMES, 0)
    queue = asyncio.Queue(maxsize=50000)
    errors, reconnects = [], 0
    active = 0.
    last = None
    state = "interrupted"
    print(f"BTCUSDT USD-M {run_id} -> {path}", flush=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=12)) as session:
        tasks = [asyncio.create_task(listen(session, name, queue, errors)) for name in STREAMS]
        try:
            while active < seconds and time.time() - started < max(14400, seconds + 30):
                await asyncio.sleep(2)
                for task in tasks:
                    if task.done():
                        task.result()
                rows = [queue.get_nowait() for _ in range(queue.qsize())]
                for row in rows:
                    name = row["stream"]
                    counts[name] += 1
                    latest[name] = max(latest[name], row["trade_ms"])
                watermark = min(latest.values())
                if watermark and last and 0 < watermark - last <= 15000:
                    active += (watermark - last) / 1000
                last = watermark
                faults, errors[:] = errors[:], []
                reconnects += len(faults)
                await asyncio.to_thread(flush, con, run_id, rows, faults, active, "recording")
                if preview and active >= 420:
                    dest = path.with_name(f"{run_id}_preview.parquet")
                    await asyncio.to_thread(con.execute,
                        "COPY (SELECT * FROM market_events WHERE run_id=?) TO ? (FORMAT PARQUET)",
                        [run_id, str(dest)])
                    preview = False
                info = dict(run_id=run_id, state="recording", seconds=round(active, 3),
                            target_seconds=seconds, received=counts, latest_ms=latest, errors=reconnects)
                status.write_text(json.dumps(info), encoding="utf-8")
                if time.time() - started > 120 and not watermark:
                    raise RuntimeError("Cannot establish all streams in two minutes")
            state = "complete" if active >= seconds else "time_limit"
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            flush(con, run_id, [queue.get_nowait() for _ in range(queue.qsize())], errors, active, state)
            con.close()
            final = dict(run_id=run_id, state=state, seconds=round(active, 3), target_seconds=seconds,
                         received=counts, latest_ms=latest, errors=reconnects)
            status.write_text(json.dumps(final), encoding="utf-8")
            print(final, flush=True)
    if state != "complete":
        raise RuntimeError("Insufficient simultaneous stream time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=125)
    parser.add_argument("--db", type=Path, default=DATABASE)
    parser.add_argument("--preview", action="store_true", help="Save a first seven-minute research slice")
    args = parser.parse_args()
    if not 1 <= args.minutes <= 240:
        parser.error("Choose 1 to 240 minutes")
    asyncio.run(record(args.db, args.minutes * 60, args.preview))


if __name__ == "__main__":
    main()
