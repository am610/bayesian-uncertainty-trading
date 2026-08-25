from bayesian_trading.baselines import deterministic_predictions, fit_deterministic_models, forecast_metrics
from bayesian_trading.features import build_market_features, chronological_partitions
from test_features import sample_prices


def test_deterministic_baselines_produce_aligned_metrics() -> None:
    frames = {
        symbol: sample_prices(400)
        for symbol in ["SPY", "QQQ", "IWM", "TLT", "GLD", "^VIX"]
    }
    parts = chronological_partitions(build_market_features(frames))
    models = fit_deterministic_models(parts["train"])
    predictions = deterministic_predictions(models, parts["validation"])
    metrics = forecast_metrics(predictions)
    assert predictions.index.equals(parts["validation"].index)
    assert set(metrics) == {"ridge", "tree"}
