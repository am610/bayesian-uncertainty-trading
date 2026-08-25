"""Public market data retrieval and validation."""

from __future__ import annotations

import pandas as pd


def load_adjusted_market_data(
    symbols: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """Download adjusted daily observations from Yahoo Finance."""

    import yfinance as yf

    if not symbols or any(not symbol.strip() for symbol in symbols):
        raise ValueError("At least one nonempty symbol is required")
    raw = yf.download(
        symbols,
        start=start,
        end=end,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no observations")
    output = {}
    for symbol in symbols:
        frame = raw[symbol].copy() if len(symbols) > 1 else raw.copy()
        frame.columns = [str(column).lower() for column in frame.columns]
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
        required = ["open", "high", "low", "close", "volume"]
        if any(column not in frame for column in required):
            raise ValueError(f"Missing price columns for {symbol}")
        output[symbol] = frame[required].dropna().astype(float)
    return output

