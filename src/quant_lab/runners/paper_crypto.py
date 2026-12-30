"""
Run the durable spot paper account or the original Nautilus sandbox baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from nautilus_trader.adapters.binance.common.enums import BinanceAccountType
from nautilus_trader.adapters.binance.config import BinanceDataClientConfig
from nautilus_trader.adapters.binance.factories import BinanceLiveDataClientFactory
from nautilus_trader.adapters.sandbox.config import SandboxExecutionClientConfig
from nautilus_trader.adapters.sandbox.factory import SandboxLiveExecClientFactory
from nautilus_trader.config import (
    CacheConfig,
    InstrumentProviderConfig,
    LiveExecEngineConfig,
    LoggingConfig,
    TradingNodeConfig,
)
from nautilus_trader.live.node import TradingNode
from nautilus_trader.model.identifiers import InstrumentId

from quant_lab.config import CRYPTO_UNIVERSE, DATA_DIR
from quant_lab.paper_ledger import PaperLedger
from quant_lab.strategies.crypto_cta import CryptoTrendCTAConfig, CryptoTrendCTAStrategy
from quant_lab.strategies.persistent_paper import PersistentPaperCTA


def build_paper_node(
    bar_spec: str = "4-HOUR-LAST",
    starting_usdt: int = 100_000,
    log_level: str = "INFO",
) -> TradingNode:
    inst_ids = frozenset(
        InstrumentId.from_str(f"{asset.nautilus_symbol}.BINANCE")
        for asset in CRYPTO_UNIVERSE
    )
    bar_types = tuple(
        f"{asset.nautilus_symbol}.BINANCE-{bar_spec}-EXTERNAL"
        for asset in CRYPTO_UNIVERSE
    )

    config = TradingNodeConfig(
        trader_id="QL-CRYPTO-PAPER-001",
        logging=LoggingConfig(log_level=log_level, log_colors=True),
        exec_engine=LiveExecEngineConfig(reconciliation=False),
        data_clients={
            "BINANCE": BinanceDataClientConfig(
                account_type=BinanceAccountType.SPOT,
                instrument_provider=InstrumentProviderConfig(load_ids=inst_ids),
            ),
        },
        exec_clients={
            "BINANCE": SandboxExecutionClientConfig(
                venue="BINANCE",
                starting_balances=[f"{starting_usdt} USDT"],
                oms_type="NETTING",
                account_type="CASH",
                bar_execution=True,
                trade_execution=True,
            ),
        },
        timeout_connection=20.0,
        timeout_reconciliation=10.0,
        timeout_portfolio=10.0,
        timeout_disconnection=10.0,
    )

    node = TradingNode(config=config)
    node.add_data_client_factory("BINANCE", BinanceLiveDataClientFactory)
    node.add_exec_client_factory("BINANCE", SandboxLiveExecClientFactory)

    strategy = CryptoTrendCTAStrategy(
        config=CryptoTrendCTAConfig(
            bar_types=bar_types,
            venue_name="BINANCE",
        )
    )
    node.trader.add_strategy(strategy)
    node.build()
    return node


def run_persistent_paper(bar_spec: str, starting_usdt: int, duration: int, db: Path, log_level: str) -> None:
    bar_types = tuple(f"{asset.nautilus_symbol}.BINANCE-{bar_spec}-EXTERNAL" for asset in CRYPTO_UNIVERSE)
    settings = {"bar_types": list(bar_types), "initial_cash": starting_usdt, "model": "spot-cta-v1"}
    ledger = PaperLedger(db, settings, starting_usdt)
    deadline = time.monotonic() + duration if duration else float("inf")
    backoff = 2
    try:
        while time.monotonic() < deadline:
            reason = []
            loop = asyncio.new_event_loop()
            stop_task = None
            node = TradingNode(config=TradingNodeConfig(
                trader_id="QL-CRYPTO-PAPER-002",
                logging=LoggingConfig(log_level=log_level, log_colors=False),
                cache=CacheConfig(tick_capacity=100, bar_capacity=512),
                exec_engine=LiveExecEngineConfig(reconciliation=False),
                data_clients={"BINANCE": BinanceDataClientConfig(
                    account_type=BinanceAccountType.SPOT,
                    use_agg_trade_ticks=True,
                    instrument_provider=InstrumentProviderConfig(load_ids=frozenset(
                        InstrumentId.from_str(f"{asset.nautilus_symbol}.BINANCE") for asset in CRYPTO_UNIVERSE
                    )),
                )},
                timeout_connection=20,
                timeout_disconnection=8,
                timeout_post_stop=1,
            ), loop=loop)

            def halt():
                nonlocal stop_task
                if stop_task is None:
                    stop_task = loop.create_task(node.stop_async())

            def restart(message):
                if not reason:
                    reason.append(message)
                    halt()

            strategy = PersistentPaperCTA(CryptoTrendCTAConfig(bar_types=bar_types), ledger, restart)
            run_start = time.monotonic()
            try:
                node.add_data_client_factory("BINANCE", BinanceLiveDataClientFactory)
                node.trader.add_strategy(strategy)
                node.build()
                if duration:
                    loop.call_later(max(0, deadline - time.monotonic()), halt)
                loop.call_later(35, lambda: None if strategy.started else restart("Binance startup timed out"))
                node.run(raise_exception=True)
            except (OSError, RuntimeError) as error:
                reason.append(type(error).__name__)
                if node.is_running():
                    halt()
            finally:
                if stop_task is not None:
                    loop.run_until_complete(stop_task)
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                strategy.close_worker()
                node.dispose()
            if not reason or time.monotonic() >= deadline:
                break
            ledger.alert(f"restart:{strategy.run_id}", f"Paper node restarting: {reason[0]}")
            print(f"Paper node retry in {backoff}s ({reason[0]})", flush=True)
            time.sleep(min(backoff, max(0, deadline - time.monotonic())))
            backoff = 2 if time.monotonic() - run_start > 300 else min(backoff * 2, 60)
    finally:
        ledger.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument(
        "--bar-spec",
        default="4-HOUR-LAST",
        help="Nautilus bar spec, e.g. 4-HOUR-LAST (production) or 1-MINUTE-LAST (smoke test)",
    )
    parser.add_argument(
        "--starting-usdt",
        type=int,
        default=100_000,
        help="Virtual starting USDT balance in sandbox",
    )
    parser.add_argument(
        "--duration-sec",
        type=int,
        default=0,
        help="Auto-stop after N seconds (0 = run 24/7 until Ctrl+C)",
    )
    parser.add_argument("--legacy-sandbox", action="store_true", help="Use the original transient sandbox")
    parser.add_argument("--db", type=Path, default=DATA_DIR / "paper_crypto.duckdb")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.starting_usdt <= 0 or args.duration_sec < 0:
        parser.error("starting USDT must be positive and duration cannot be negative")
    if not args.legacy_sandbox:
        run_persistent_paper(args.bar_spec, args.starting_usdt, args.duration_sec, args.db, args.log_level)
        return

    node = build_paper_node(bar_spec=args.bar_spec, starting_usdt=args.starting_usdt, log_level=args.log_level)
    if args.duration_sec > 0:
        node.kernel.loop.call_later(args.duration_sec, node.stop)

    try:
        node.run()
    finally:
        node.dispose()


if __name__ == "__main__":
    main()
