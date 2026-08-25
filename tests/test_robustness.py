import numpy as np
import pandas as pd

from bayesian_trading.robustness import stationary_block_bootstrap, standardized_mean_shift


def test_standardized_shift_recovers_one_sigma_change() -> None:
    training = pd.DataFrame({"x": [-1.0, 1.0]})
    scale = training["x"].std(ddof=1)
    testing = pd.DataFrame({"x": [scale, scale]})
    assert np.isclose(standardized_mean_shift(training, testing)["x"], 1.0)


def test_bootstrap_returns_requested_sample_count() -> None:
    returns = pd.Series(np.linspace(-0.01, 0.01, 100))
    result = stationary_block_bootstrap(returns, samples=25, expected_block_length=5)
    assert len(result) == 25

