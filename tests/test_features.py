import numpy as np
import pandas as pd

from bayesian_trading.features import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    build_features,
    build_market_features,
    chronological_partitions,
)


def sample_prices(rows: int = 200) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = 100 * np.exp(np.linspace(0, 0.2, rows) + 0.01 * np.sin(np.arange(rows)))
    return pd.DataFrame({"close": close, "volume": np.linspace(1000, 2000, rows)}, index=index)


def test_features_are_finite_and_include_next_return_target() -> None:
    features = build_features(sample_prices())
    assert set(BASE_FEATURE_COLUMNS).issubset(features.columns)
    assert np.isfinite(features.to_numpy()).all()


def test_partitions_preserve_time_order() -> None:
    parts = chronological_partitions(build_features(sample_prices()))
    assert parts["train"].index.max() < parts["validation"].index.min()
    assert parts["validation"].index.max() < parts["test"].index.min()


def test_market_features_include_context_without_missing_values() -> None:
    frames = {symbol: sample_prices() for symbol in ["SPY", "QQQ", "IWM", "TLT", "GLD", "^VIX"]}
    features = build_market_features(frames)
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert not features.isna().any().any()
