"""Opt-in real Binance feed fault injection using only the paper node connection."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from quant_lab.runners import paper_crypto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="Existing non-production 1-minute paper DB")
    args = parser.parse_args()
    with duckdb.connect(str(args.db), read_only=True) as db:
        before = db.execute("SELECT count(*) FROM paper_fills").fetchone()[0]
        assert before > 0, "Recovery test requires at least one prior paper fill"

    initial_states = []
    actual_strategy = paper_crypto.PersistentPaperCTA
    actual_node = paper_crypto.TradingNode

    class ObservedPaper(actual_strategy):
        def __init__(self, config, ledger, restart):
            super().__init__(config, ledger, restart)
            initial_states.append((self.run_id, self.cash, dict(self.quantities)))

    class FaultNode(actual_node):
        injected = False

        def build(self):
            super().build()
            if not FaultNode.injected:
                FaultNode.injected = True
                self.kernel.loop.call_later(16, self.kernel.data_engine.disconnect)

    paper_crypto.TradingNode = FaultNode
    paper_crypto.PersistentPaperCTA = ObservedPaper
    paper_crypto.run_persistent_paper("1-MINUTE-LAST", 100_000, 185, args.db, "INFO")
    assert len(initial_states) >= 2, "No watchdog restart after the feed was disconnected"
    assert any(qty > 0 for qty in initial_states[0][2].values()), "Original positions did not reload"
    with duckdb.connect(str(args.db), read_only=True) as db:
        counts = db.execute("SELECT count(*) FROM paper_fills").fetchone()[0]
        assert counts >= before, "Paper trades were lost after restart"
        restart_id = initial_states[-1][0]
        assert db.execute("SELECT max(warmed) FROM paper_health WHERE run_id = ? AND healthy", [restart_id]).fetchone()[0] == 3
        assert db.execute("SELECT count(*) FROM paper_alerts WHERE alert_id LIKE 'reconnect:%'").fetchone()[0] >= 1
    print(f"Live recovery PASS: consecutive node starts={len(initial_states)}, original fills={before}, current fills={counts}")


if __name__ == "__main__":
    main()
