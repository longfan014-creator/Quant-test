"""Fetch supplementary research datasets without replacing the legacy OHLCV tables."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import local
from time import sleep
from zipfile import ZipFile

import pandas as pd
import requests

from quant_lab.config import CRYPTO_START_DATE, CRYPTO_UNIVERSE, DATA_DIR, ETF_START_DATE, CryptoAsset, EtfAsset
from quant_lab.data.etf_fetcher import fetch_etf_daily
from quant_lab.data.store import MarketStore

ARCHIVE = "https://data.binance.vision/data/futures/um/monthly"
ARCHIVE_S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly"
FX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_thread = local()

# Fixed study universe with listing and liquidity evidence from December 2022.
CARVER_UNIVERSE = CRYPTO_UNIVERSE + (
    CryptoAsset("BNB/USDT", "BNBUSDT", "BNB", price_precision=2, size_precision=2),
    CryptoAsset("XRP/USDT", "XRPUSDT", "XRP", price_precision=4, size_precision=1),
    CryptoAsset("DOGE/USDT", "DOGEUSDT", "DOGE", price_precision=5, size_precision=0),
    CryptoAsset("LINK/USDT", "LINKUSDT", "LINK", price_precision=3, size_precision=2),
    CryptoAsset("AVAX/USDT", "AVAXUSDT", "AVAX", price_precision=3, size_precision=1),
)
CARVER_ELIGIBILITY_MONTH = "2022-12"

# One or more investable mainland ETFs per broad sector, with history starting
# at the first available trading date. This is a fixed illustrative universe.
SECTORS = {
    "能源": ("159930", "561360"),
    "材料": ("512400", "159944", "516650"),
    "工业": ("512660", "159667", "516160"),
    "可选消费": ("159936", "516110", "159766"),
    "必选消费": ("159928", "512690", "159825"),
    "医疗保健": ("512010", "512170", "159883"),
    "金融": ("512800", "512880", "159841"),
    "信息技术": ("515000", "512480", "159995"),
    "通信服务": ("515880", "159869", "516010"),
    "公用事业": ("159611", "560580"),
    "房地产": ("512200", "159768"),
}
INDUSTRY_ETFS = tuple(
    EtfAsset(code, "XSHE" if code.startswith("159") else "XSHG", sector, "sector")
    for sector, codes in SECTORS.items() for code in codes
)


def download(url: str, **params) -> requests.Response:
    if not hasattr(_thread, "http"):
        _thread.http = requests.Session()
    for attempt in range(5):
        try:
            response = _thread.http.get(url, params=params, timeout=(12, 25))
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise
            sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


def futures_month(symbol: str, kind: str, month: str, *, cache_dir=None, archive_url=ARCHIVE) -> pd.DataFrame:
    stem = f"{symbol}-{kind if kind == 'fundingRate' else '4h'}-{month}"
    folder = f"{symbol}" if kind == "fundingRate" else f"{symbol}/4h"
    path = (DATA_DIR / "binance_um" if cache_dir is None else cache_dir) / kind / stem
    csv_path = path.with_suffix(".parquet")
    if csv_path.exists():
        return pd.read_parquet(csv_path)
    response = download(f"{archive_url}/{kind}/{folder}/{stem}.zip")
    with ZipFile(BytesIO(response.content)) as archive:
        with archive.open(f"{stem}.csv") as handle:
            raw = pd.read_csv(handle, header=None)
    if kind == "fundingRate":
        data = pd.DataFrame({
            "timestamp": pd.to_datetime(pd.to_numeric(raw[0], errors="coerce"), unit="ms", utc=True),
            "interval_hours": pd.to_numeric(raw[1], errors="coerce"),
            "rate": pd.to_numeric(raw[2], errors="coerce"),
        }).dropna()
    else:
        data = raw.iloc[:, :6].apply(pd.to_numeric, errors="coerce").dropna()
        data.columns = ["timestamp", "open", "high", "low", "close", "volume"]
        data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
    if data.empty or data["timestamp"].duplicated().any():
        raise ValueError(f"Invalid archive: {stem}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(".tmp")
    data.to_parquet(tmp, index=False)
    tmp.replace(csv_path)
    return data


def futures_history(symbol: str, kind: str) -> pd.DataFrame:
    prefix = f"{symbol}-{'fundingRate' if kind == 'fundingRate' else '4h'}-"
    paths = sorted((DATA_DIR / "binance_um" / kind).glob(f"{prefix}*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Binance USDT futures {kind} for {symbol}. Run ql-research-data futures.")
    supplement = DATA_DIR / "binance_um" / kind / f"{symbol}-supplement.parquet"
    if supplement.exists():
        paths.append(supplement)
    result = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    result = result.set_index("timestamp").sort_index()
    if not result.index.is_unique:
        raise ValueError(f"Overlapping {kind} archives for {symbol}")
    return result


def sync_futures(start: str, end: str, assets=CRYPTO_UNIVERSE, *, archive_url=ARCHIVE) -> None:
    months = [str(month) for month in pd.period_range(start, end, freq="M")]
    jobs = [(asset.nautilus_symbol, kind, month) for month in months
            for asset in assets for kind in ("klines", "markPriceKlines", "fundingRate")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(lambda job: len(futures_month(*job, archive_url=archive_url)), jobs))
    print(f"Binance USD-M archive: {len(counts)} monthly files, {sum(counts)} records")
    for asset in assets:
        symbol = asset.nautilus_symbol
        trades = futures_history(symbol, "klines")
        marks = futures_history(symbol, "markPriceKlines")
        missing = trades.index.difference(marks.index)
        if not len(missing):
            continue
        recovered = []
        for stamp in missing:
            ms = int(stamp.timestamp() * 1000)
            records = download(
                "https://fapi.binance.com/fapi/v1/markPriceKlines", symbol=symbol,
                interval="4h", startTime=ms, endTime=ms + 4 * 3600 * 1000 - 1, limit=1,
            ).json()
            if records and int(records[0][0]) == ms:
                recovered.append([stamp, *(float(v) for v in records[0][1:6])])
        if recovered:
            path = DATA_DIR / "binance_um" / "markPriceKlines" / f"{symbol}-supplement.parquet"
            extra = pd.DataFrame(recovered, columns=["timestamp", "open", "high", "low", "close", "volume"])
            if path.exists():
                extra = pd.concat([pd.read_parquet(path), extra]).drop_duplicates("timestamp")
            extra.to_parquet(path, index=False)
        print(f"{symbol}: recovered {len(recovered)} of {len(missing)} absent archived mark candles via REST")


def carver_listing_evidence(*, fetch=False) -> pd.DataFrame:
    evidence_dir = DATA_DIR / "binance_um" / "eligibility"
    rows = []
    for asset in CARVER_UNIVERSE:
        symbol = asset.nautilus_symbol
        month = CARVER_ELIGIBILITY_MONTH
        if fetch:
            tape = futures_month(symbol, "klines", month, cache_dir=evidence_dir, archive_url=ARCHIVE_S3)
        else:
            tape = pd.read_parquet(evidence_dir / "klines" / f"{symbol}-4h-{month}.parquet")
        start = pd.Timestamp(f"{month}-01", tz="UTC")
        expected = pd.date_range(start, start + pd.offsets.MonthBegin(), freq="4h", inclusive="left")
        if not pd.DatetimeIndex(tape["timestamp"]).equals(expected):
            raise ValueError(f"{symbol}: incomplete pre-IS listing evidence")
        quote_proxy = (tape["volume"] * tape["close"]).groupby(tape["timestamp"].dt.normalize()).sum()
        if not quote_proxy.gt(0).all():
            raise ValueError(f"{symbol}: non-positive pre-IS daily volume")
        rows.append({"symbol": symbol, "first_verified_utc": expected[0], "bars": len(tape),
                     "median_daily_turnover_usdt_proxy": quote_proxy.median(),
                     "archive": f"{ARCHIVE}/klines/{symbol}/4h/{symbol}-4h-{month}.zip"})
    return pd.DataFrame(rows)


def sync_industries() -> None:
    def fetch(asset: EtfAsset) -> tuple[EtfAsset, pd.DataFrame]:
        data = fetch_etf_daily(asset, start_date=ETF_START_DATE)
        if data.empty:
            raise ValueError(f"No ETF data for {asset.code} ({asset.name})")
        return asset, data

    store = MarketStore()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for asset, data in pool.map(fetch, INDUSTRY_ETFS):
                print(f"{asset.code} {asset.name}: {store.upsert_etf(data)} bars", flush=True)
    finally:
        store.close()


def sync_fx() -> None:
    warmup_start = (pd.Timestamp(CRYPTO_START_DATE) - pd.Timedelta(days=31)).date().isoformat()
    response = download(FX_URL, id="DEXCHUS", cosd=warmup_start)
    data = pd.read_csv(BytesIO(response.content))
    data.columns = ["date", "cny_per_usd"]
    data["date"] = pd.to_datetime(data["date"], utc=True)
    data["cny_per_usd"] = pd.to_numeric(data["cny_per_usd"], errors="coerce")
    data = data.dropna()
    if data.empty or not data["cny_per_usd"].gt(0).all():
        raise ValueError("Missing or invalid DEXCHUS observations")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(DATA_DIR / "dexchus.parquet", index=False)
    print(f"FRED DEXCHUS: {len(data)} observations, last {data['date'].max().date()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("futures", "futures-carver", "industries", "fx"))
    parser.add_argument("--start-month", default=CRYPTO_START_DATE[:7])
    parser.add_argument("--end-month", default=str(pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M") - 1))
    args = parser.parse_args()
    if args.dataset == "futures":
        sync_futures(args.start_month, args.end_month)
    elif args.dataset == "futures-carver":
        print(carver_listing_evidence(fetch=True).drop(columns="archive").to_string(index=False), flush=True)
        sync_futures(args.start_month, args.end_month, CARVER_UNIVERSE, archive_url=ARCHIVE_S3)
    elif args.dataset == "industries":
        sync_industries()
    else:
        sync_fx()


if __name__ == "__main__":
    main()
