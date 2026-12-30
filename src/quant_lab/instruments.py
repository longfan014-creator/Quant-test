"""NautilusTrader instrument builders and OHLCV -> Bar conversion helpers."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
from nautilus_trader.model.currencies import BTC, CNY, ETH, USDT
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, CurrencyType, PriceType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CurrencyPair, Equity
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler

from quant_lab.config import CryptoAsset, EtfAsset

BINANCE_VENUE = Venue("BINANCE")
CN_ETF_VENUE = Venue("CN_ETF")

_CRYPTO_CURRENCIES: dict[str, Currency] = {
    "BTC": BTC,
    "ETH": ETH,
    "SOL": Currency(code="SOL", precision=8, iso4217=0, name="Solana", currency_type=CurrencyType.CRYPTO),
}


def make_binance_spot_instrument(
    asset: CryptoAsset,
    maker_fee: str = "0.001",
    taker_fee: str = "0.001",
) -> CurrencyPair:
    """Create a realistic Binance Spot CurrencyPair instrument."""
    base_ccy = _CRYPTO_CURRENCIES.get(
        asset.base_currency,
        Currency(
            code=asset.base_currency,
            precision=8,
            iso4217=0,
            name=asset.base_currency,
            currency_type=CurrencyType.CRYPTO,
        ),
    )
    price_inc = Price(10 ** (-asset.price_precision), precision=asset.price_precision)
    size_inc = Quantity(10 ** (-asset.size_precision), precision=asset.size_precision)
    return CurrencyPair(
        instrument_id=InstrumentId(symbol=Symbol(asset.nautilus_symbol), venue=BINANCE_VENUE),
        raw_symbol=Symbol(asset.nautilus_symbol),
        base_currency=base_ccy,
        quote_currency=USDT,
        price_precision=asset.price_precision,
        size_precision=asset.size_precision,
        price_increment=price_inc,
        size_increment=size_inc,
        lot_size=None,
        max_quantity=Quantity(1_000_000, precision=asset.size_precision),
        min_quantity=size_inc,
        max_notional=None,
        min_notional=Money(10.0, USDT),
        max_price=Price(1_000_000.0, precision=asset.price_precision),
        min_price=price_inc,
        margin_init=Decimal(0),
        margin_maint=Decimal(0),
        maker_fee=Decimal(maker_fee),
        taker_fee=Decimal(taker_fee),
        ts_event=0,
        ts_init=0,
    )


def make_cn_etf_instrument(
    asset: EtfAsset,
    commission_rate: str = "0.00015",
) -> Equity:
    """
    Create an A-Share / Cross-Border ETF Equity instrument on a unified CNY venue.

    Notes:
    - A-share ETFs trade in 100-share lots (1 手 = 100 份) and are exempt from stamp duty.
    - Commission + exchange fee is conservatively modeled at 1.5 bps per side (0.00015).
    """
    return Equity(
        instrument_id=InstrumentId(symbol=Symbol(asset.code), venue=CN_ETF_VENUE),
        raw_symbol=Symbol(f"{asset.code}.{asset.exchange}"),
        currency=CNY,
        price_precision=3,
        price_increment=Price.from_str("0.001"),
        lot_size=Quantity.from_int(100),
        isin=f"CN{asset.code}0000",
        maker_fee=Decimal(commission_rate),
        taker_fee=Decimal(commission_rate),
        ts_event=0,
        ts_init=0,
    )


def make_bar_type(instrument_id: InstrumentId, step: int, aggregation: BarAggregation) -> BarType:
    return BarType(
        instrument_id=instrument_id,
        bar_spec=BarSpecification(step=step, aggregation=aggregation, price_type=PriceType.LAST),
        aggregation_source=AggregationSource.EXTERNAL,
    )


def df_to_nautilus_bars(
    df: pd.DataFrame,
    bar_type: BarType,
    instrument: CurrencyPair | Equity,
) -> list[Bar]:
    """Convert a UTC-indexed OHLCV DataFrame into NautilusTrader Bar objects (pandas 3 CoW safe)."""
    clean = df[["open", "high", "low", "close", "volume"]].copy()
    if clean.index.tz is None:
        clean.index = clean.index.tz_localize("UTC")
    else:
        clean.index = clean.index.tz_convert("UTC")
    clean = clean.sort_index()

    p_prec = instrument.price_precision
    s_prec = instrument.size_precision
    # pandas 3.x defaults DatetimeIndex to microsecond resolution; convert explicitly to ns for Nautilus
    ts_ns = clean.index.as_unit("ns").asi8
    opens = clean["open"].to_numpy(dtype=float)
    highs = clean["high"].to_numpy(dtype=float)
    lows = clean["low"].to_numpy(dtype=float)
    closes = clean["close"].to_numpy(dtype=float)
    vols = clean["volume"].to_numpy(dtype=float)

    # Nautilus Quantity uses fixed-point uint64; cap extreme ETF surge volumes cleanly
    max_vol = 10_000_000_000.0 if s_prec == 0 else 1_000_000_000.0
    bars: list[Bar] = []
    for i in range(len(clean)):
        t = int(ts_ns[i])
        bars.append(
            Bar(
                bar_type=bar_type,
                open=Price(opens[i], precision=p_prec),
                high=Price(highs[i], precision=p_prec),
                low=Price(lows[i], precision=p_prec),
                close=Price(closes[i], precision=p_prec),
                volume=Quantity(min(max(vols[i], 0.0), max_vol), precision=s_prec),
                ts_event=t,
                ts_init=t,
            )
        )
    return bars
