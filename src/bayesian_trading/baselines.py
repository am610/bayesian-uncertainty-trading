"""Deterministic forecast baselines and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS


def fit_deterministic_models(training: pd.DataFrame) -> dict[str, object]:
    """Fit simple linear and nonlinear baselines on training observations."""

    scaler = StandardScaler().fit(training[FEATURE_COLUMNS])
    transformed = scaler.transform(training[FEATURE_COLUMNS])
    target = training["target_return"].to_numpy()
    ridge = Ridge(alpha=10.0).fit(transformed, target)
    tree = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        l2_regularization=1.0,
        random_state=42,
    ).fit(transformed, target)
    return {"scaler": scaler, "ridge": ridge, "tree": tree}


def deterministic_predictions(models: dict[str, object], frame: pd.DataFrame) -> pd.DataFrame:
    """Generate aligned forecasts from both deterministic baselines."""

    transformed = models["scaler"].transform(frame[FEATURE_COLUMNS])
    return pd.DataFrame(
        {
            "ridge": models["ridge"].predict(transformed),
            "tree": models["tree"].predict(transformed),
            "actual": frame["target_return"].to_numpy(),
        },
        index=frame.index,
    )


def forecast_metrics(predictions: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Summarize magnitude accuracy and directional agreement."""

    output = {}
    for model in ["ridge", "tree"]:
        forecast = predictions[model]
        actual = predictions["actual"]
        output[model] = {
            "root_mean_squared_error": float(np.sqrt(mean_squared_error(actual, forecast))),
            "direction_accuracy": float((np.sign(forecast) == np.sign(actual)).mean()),
            "forecast_correlation": float(forecast.corr(actual)),
        }
    return output

