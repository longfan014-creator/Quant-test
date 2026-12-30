"""Local DuckDB + Parquet market data store for both Crypto and A-Share ETFs."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from quant_lab.config import DB_PATH, PARQUET_DIR, ensure_dirs


class MarketStore:
    """Thin DuckDB wrapper enforcing deduplicated, UTC-timestamped OHLCV storage."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_dirs()
        self.db_path = db_path
        self.con = duckdb.connect(str(db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS crypto_ohlcv (
                symbol      VARCHAR NOT NULL,
                timeframe   VARCHAR NOT NULL,
                timestamp   TIMESTAMPTZ NOT NULL,
                open        DOUBLE NOT NULL,
                high        DOUBLE NOT NULL,
                low         DOUBLE NOT NULL,
                close       DOUBLE NOT NULL,
                volume      DOUBLE NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            );
            """
        )
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS etf_daily (
                symbol      VARCHAR NOT NULL,
                exchange    VARCHAR NOT NULL,
                adjust      VARCHAR NOT NULL,
                timestamp   TIMESTAMPTZ NOT NULL,
                open        DOUBLE NOT NULL,
                high        DOUBLE NOT NULL,
                low         DOUBLE NOT NULL,
                close       DOUBLE NOT NULL,
                volume      DOUBLE NOT NULL,
                amount      DOUBLE,
                PRIMARY KEY (symbol, adjust, timestamp)
            );
            """
        )

    def upsert_crypto(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        self.con.register("tmp_crypto", df)
        self.con.execute(
            """
            INSERT OR REPLACE INTO crypto_ohlcv
            SELECT symbol, timeframe, timestamp, open, high, low, close, volume
            FROM tmp_crypto
            """
        )
        self.con.unregister("tmp_crypto")
        return len(df)

    def upsert_etf(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        self.con.register("tmp_etf", df)
        self.con.execute(
            """
            INSERT OR REPLACE INTO etf_daily
            SELECT symbol, exchange, adjust, timestamp, open, high, low, close, volume, amount
            FROM tmp_etf
            """
        )
        self.con.unregister("tmp_etf")
        return len(df)

    def load_crypto(
        self,
        symbol: str,
        timeframe: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list[object] = [symbol, timeframe]
        if start:
            clauses.append("timestamp >= CAST(? AS TIMESTAMPTZ)")
            params.append(start)
        if end:
            clauses.append("timestamp < CAST(? AS TIMESTAMPTZ)")
            params.append(end)
        sql = f"""
            SELECT timestamp, open, high, low, close, volume
            FROM crypto_ohlcv
            WHERE {' AND '.join(clauses)}
            ORDER BY timestamp ASC
        """
        df = self.con.execute(sql, params).df()
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        return df

    def load_etf(
        self,
        symbol: str,
        adjust: str = "hfq",
        start: str | None = None,
        end: str | None = None,
        *,
        include_amount: bool = False,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "adjust = ?"]
        params: list[object] = [symbol, adjust]
        if start:
            clauses.append("timestamp >= CAST(? AS TIMESTAMPTZ)")
            params.append(start)
        if end:
            clauses.append("timestamp < CAST(? AS TIMESTAMPTZ)")
            params.append(end)
        amount = ", amount" if include_amount else ""
        sql = f"""
            SELECT timestamp, open, high, low, close, volume{amount}
            FROM etf_daily
            WHERE {' AND '.join(clauses)}
            ORDER BY timestamp ASC
        """
        df = self.con.execute(sql, params).df()
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        return df

    def export_parquet(self) -> None:
        """Export full DuckDB tables to Parquet for fast sharing / inspection."""
        ensure_dirs()
        self.con.execute(
            f"COPY (SELECT * FROM crypto_ohlcv ORDER BY symbol, timestamp) TO '{(PARQUET_DIR / 'crypto_ohlcv.parquet').as_posix()}' (FORMAT PARQUET)"
        )
        self.con.execute(
            f"COPY (SELECT * FROM etf_daily ORDER BY symbol, timestamp) TO '{(PARQUET_DIR / 'etf_daily.parquet').as_posix()}' (FORMAT PARQUET)"
        )

    def summary(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        c = self.con.execute(
            """
            SELECT symbol, timeframe, COUNT(*) AS bars,
                   MIN(timestamp) AS start_ts, MAX(timestamp) AS end_ts
            FROM crypto_ohlcv
            GROUP BY symbol, timeframe
            ORDER BY symbol
            """
        ).df()
        e = self.con.execute(
            """
            SELECT symbol, exchange, adjust, COUNT(*) AS bars,
                   MIN(timestamp) AS start_ts, MAX(timestamp) AS end_ts
            FROM etf_daily
            GROUP BY symbol, exchange, adjust
            ORDER BY symbol
            """
        ).df()
        return c, e

    def close(self) -> None:
        self.con.close()
