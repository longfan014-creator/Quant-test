"""Compare the paper fill model with legacy replay, or assess a finished soak database."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd

from quant_lab.comparison import BacktestResult, comparison
from quant_lab.config import CRYPTO_OOS_SPLIT, REPORTS_DIR
from quant_lab.runners.audit_baselines import BaselineMarket, load_baseline_result
from quant_lab.strategies.crypto_cta import CryptoTrendCTAStrategy
from quant_lab.strategies.persistent_paper import PersistentPaperCTA


class PaperReplay(PersistentPaperCTA):
    """Run the live decision and fill methods over frozen bars without I/O."""

    def __init__(self, config):
        account = SimpleNamespace(state={"cash": 100_000, "qty": {}, "market": {}})
        super().__init__(config, account, None)
        self.fills = []
        self.entries = {}
        self.closed = []

    def on_start(self):
        CryptoTrendCTAStrategy.on_start(self)

    def on_bar(self, bar):
        self.fill = None
        self.active_ts = bar.ts_event
        CryptoTrendCTAStrategy.on_bar(self, bar)
        ts = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC")
        self.equity_history.append((ts, self._mark_to_market_equity()))
        if self.fill is not None:
            _, symbol, side, quantity, price, fee = self.fill
            self.fills.append(ts)
            if side == "BUY":
                self.entries[symbol] = quantity * price + fee
            else:
                self.closed.append((ts, quantity * price - fee - self.entries.pop(symbol)))

    def on_stop(self):
        self.close_worker()
        CryptoTrendCTAStrategy.on_stop(self)

    def replay_result(self):
        pnl = pd.Series([pnl for _, pnl in self.closed],
                        index=pd.DatetimeIndex([ts for ts, _ in self.closed], tz="UTC"), dtype=float)
        return BacktestResult(self.get_equity_series(), pd.DatetimeIndex(self.fills, tz="UTC"), pnl)


def check_soak(db_path: Path) -> dict:
    with duckdb.connect(str(db_path), read_only=True) as db:
        health = db.execute("SELECT * FROM paper_health ORDER BY ts").df()
        counts = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("paper_nav", "paper_orders", "paper_fills")}
    mature = health.loc[health["uptime_sec"] >= 600]
    established = mature.loc[mature["uptime_sec"] < 4200]
    max_uptime = float(health["uptime_sec"].max()) if len(health) else 0
    if len(established) and len(mature):
        growth = float((mature["process_rss_bytes"].max() - established["process_rss_bytes"].median()) / 2**20)
        max_gap = float(mature["ts"].diff().dt.total_seconds().max()) if len(mature) > 1 else None
    else:
        growth, max_gap = None, None
    return {
        "pass": bool(max_uptime >= 172800 and health["run_id"].nunique() == 1
                     and mature["healthy"].all() and max_gap is not None and max_gap < 90
                     and growth is not None and growth <= 64 and counts["paper_nav"] >= 2),
        "observed_hours": max_uptime / 3600,
        "node_runs": int(health["run_id"].nunique()),
        "samples": len(health), "max_gap_sec": max_gap, "peak_rss_growth_mib": growth, **counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soak-db", type=Path, help="Completed DuckDB captured by the 48-hour run")
    args = parser.parse_args()
    if args.soak_db:
        outcome = check_soak(args.soak_db)
        print(json.dumps(outcome, indent=2))
        raise SystemExit(0 if outcome["pass"] else 1)
    folder = REPORTS_DIR / "paper"
    folder.mkdir(parents=True, exist_ok=True)
    result = BaselineMarket.load("crypto").run(paper_replay=PaperReplay)
    results = {"legacy_nautilus_replay": load_baseline_result("crypto"), "persistent_paper_fill_replay": result}
    metrics = comparison(results, CRYPTO_OOS_SPLIT, 365)
    metrics.to_csv(folder / "baseline_vs_new.csv", index=False)
    print(metrics[["strategy", "segment", "sharpe_daily", "fills"]].to_string(index=False))


if __name__ == "__main__":
    main()
