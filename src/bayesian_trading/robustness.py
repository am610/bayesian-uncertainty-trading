"""Bootstrap and distribution shift diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import return_summary


def stationary_block_bootstrap(
    returns: pd.Series,
    samples: int = 2000,
    expected_block_length: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Resample dependent returns with geometrically distributed blocks."""

    values = returns.dropna().to_numpy(dtype=float)
    if len(values) < 2 or samples < 1 or expected_block_length < 1:
        raise ValueError("Returns and bootstrap settings must be nonempty and positive")
    rng = np.random.default_rng(seed)
    restart_probability = 1.0 / expected_block_length
    records = []
    for _ in range(samples):
        indices = np.empty(len(values), dtype=int)
        indices[0] = rng.integers(0, len(values))
        for location in range(1, len(values)):
            if rng.random() < restart_probability:
                indices[location] = rng.integers(0, len(values))
            else:
                indices[location] = (indices[location - 1] + 1) % len(values)
        records.append(return_summary(pd.Series(values[indices])))
    return pd.DataFrame(records)


def standardized_mean_shift(training: pd.DataFrame, testing: pd.DataFrame) -> pd.Series:
    """Measure test mean movement in units of training standard deviation."""

    common = training.columns.intersection(testing.columns)
    scale = training[common].std(ddof=1).replace(0.0, np.nan)
    return ((testing[common].mean() - training[common].mean()) / scale).rename("mean_shift")

