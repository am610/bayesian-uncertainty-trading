import numpy as np
import pandas as pd

from bayesian_trading.bayesian import summarize_posterior_predictions, uncertainty_aware_positions


def test_posterior_summary_matches_draw_shape() -> None:
    draws = np.array([[0.01, -0.02], [0.02, -0.01], [0.03, 0.01]])
    summary = summarize_posterior_predictions(draws, pd.Index(["a", "b"]))
    assert summary.loc["a", "probability_positive"] == 1.0
    assert np.isclose(summary.loc["a", "posterior_mean"], 0.02)


def test_uncertainty_rule_can_abstain() -> None:
    predictions = pd.DataFrame(
        {
            "posterior_mean": [0.01, -0.01, 0.0001],
            "probability_positive": [0.9, 0.1, 0.9],
        }
    )
    positions = uncertainty_aware_positions(predictions, 0.8, 0.001)
    assert positions.tolist() == [1.0, -1.0, 0.0]
