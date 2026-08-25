"""Causal market feature and target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return_1",
    "momentum_5",
    "momentum_20",
    "volatility_20",
    "volume_score_20",
    "drawdown_60",
]


def build_features(price_frame: pd.DataFrame) -> pd.DataFrame:
    """Construct predictors known at the close and the following day target."""

    required = {"close", "volume"}
    missing = required.difference(price_frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not isinstance(price_frame.index, pd.DatetimeIndex):
        raise TypeError("Price frame index must be a DatetimeIndex")
    if (price_frame["close"] <= 0).any() or (price_frame["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative")

    close = price_frame["close"].astype(float)
    volume = price_frame["volume"].astype(float)
    daily_return = close.pct_change()
    rolling_peak = close.rolling(60).max()
    volume_mean = volume.rolling(20).mean()
    volume_scale = volume.rolling(20).std(ddof=1)
    frame = pd.DataFrame(
        {
            "return_1": daily_return,
            "momentum_5": close.pct_change(5),
            "momentum_20": close.pct_change(20),
            "volatility_20": daily_return.rolling(20).std(ddof=1) * np.sqrt(252),
            "volume_score_20": (volume - volume_mean) / volume_scale.replace(0.0, np.nan),
            "drawdown_60": close / rolling_peak - 1.0,
            "target_return": daily_return.shift(-1),
        },
        index=price_frame.index,
    )
    return frame.dropna()


def chronological_partitions(
    frame: pd.DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> dict[str, pd.DataFrame]:
    """Create contiguous research partitions without temporal leakage."""

    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Fractions must lie between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions must sum to less than one")
    train_end = int(len(frame) * train_fraction)
    validation_end = int(len(frame) * (train_fraction + validation_fraction))
    return {
        "train": frame.iloc[:train_end].copy(),
        "validation": frame.iloc[train_end:validation_end].copy(),
        "test": frame.iloc[validation_end:].copy(),
    }

