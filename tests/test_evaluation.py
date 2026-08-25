import pandas as pd

from bayesian_trading.evaluation import interval_calibration, strategy_returns


def test_strategy_cost_uses_position_changes() -> None:
    positions = pd.Series([0.0, 1.0, 1.0, -1.0])
    returns = pd.Series([0.0, 0.01, 0.01, 0.01])
    result = strategy_returns(positions, returns, cost_bps=10)
    assert result["cost"].tolist() == [0.0, 0.001, 0.0, 0.002]


def test_interval_coverage() -> None:
    predictions = pd.DataFrame(
        {"lower": [-1.0, -1.0], "upper": [1.0, 1.0], "posterior_mean": [0.0, 0.0]}
    )
    actual = pd.Series([0.5, 2.0])
    assert interval_calibration(predictions, actual)["interval_coverage"] == 0.5

