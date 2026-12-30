"""Central configuration for quant-lab dual-market research & execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"
DB_PATH = DATA_DIR / "market.duckdb"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class CryptoAsset:
    ccxt_symbol: str       # e.g. "BTC/USDT"
    nautilus_symbol: str   # e.g. "BTCUSDT"
    base_currency: str
    price_precision: int
    size_precision: int


@dataclass(frozen=True)
class EtfAsset:
    code: str              # e.g. "510300"
    exchange: str          # "XSHG" or "XSHE"
    name: str
    category: str          # "equity" | "overseas" | "commodity" | "bond"


CRYPTO_UNIVERSE: tuple[CryptoAsset, ...] = (
    CryptoAsset("BTC/USDT", "BTCUSDT", "BTC", price_precision=2, size_precision=5),
    CryptoAsset("ETH/USDT", "ETHUSDT", "ETH", price_precision=2, size_precision=4),
    CryptoAsset("SOL/USDT", "SOLUSDT", "SOL", price_precision=2, size_precision=3),
)

CRYPTO_TIMEFRAME = "4h"
CRYPTO_START_DATE = "2023-01-01"
CRYPTO_OOS_SPLIT = "2025-07-01"   # Strict IS (< split) vs OOS (>= split)

ETF_UNIVERSE: tuple[EtfAsset, ...] = (
    EtfAsset("510300", "XSHG", "沪深300ETF", "equity"),
    EtfAsset("510500", "XSHG", "中证500ETF", "equity"),
    EtfAsset("159915", "XSHE", "创业板ETF", "equity"),
    EtfAsset("513100", "XSHG", "纳指100ETF", "overseas"),
    EtfAsset("518880", "XSHG", "黄金ETF", "commodity"),
    EtfAsset("511010", "XSHG", "国债ETF", "bond"),
)

ETF_START_DATE = "2019-01-01"
ETF_OOS_SPLIT = "2024-07-01"      # Strict IS (< split) vs OOS (>= split)
ETF_SAFE_ASSET = "511010"         # Defensive bond ETF when risky assets fail trend filter


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
