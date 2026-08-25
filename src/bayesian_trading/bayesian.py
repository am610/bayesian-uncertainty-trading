"""Bayesian return regression and posterior trading decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS


@dataclass
class BayesianFit:
    scaler: StandardScaler
    inference_data: object


def fit_bayesian_regression(
    training: pd.DataFrame,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    seed: int = 42,
) -> BayesianFit:
    """Sample a robust Bayesian linear return model with weak priors."""

    import pymc as pm

    scaler = StandardScaler().fit(training[FEATURE_COLUMNS])
    predictors = scaler.transform(training[FEATURE_COLUMNS])
    target = training["target_return"].to_numpy(dtype=float)
    target_scale = float(np.std(target, ddof=1))
    if target_scale <= 0:
        raise ValueError("Training target must have positive variation")

    with pm.Model(coords={"feature": FEATURE_COLUMNS}) as model:
        x_data = pm.Data("predictors", predictors)
        intercept = pm.Normal("intercept", mu=0.0, sigma=target_scale)
        coefficients = pm.Normal("coefficients", mu=0.0, sigma=target_scale, dims="feature")
        sigma = pm.HalfNormal("sigma", sigma=target_scale)
        degrees_freedom = pm.Exponential("degrees_freedom_offset", lam=1 / 10) + 2
        mean = intercept + pm.math.dot(x_data, coefficients)
        pm.StudentT(
            "observed_return",
            nu=degrees_freedom,
            mu=mean,
            sigma=sigma,
            observed=target,
        )
        inference_data = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(chains, 4),
            random_seed=seed,
            target_accept=0.92,
            progressbar=False,
            return_inferencedata=True,
        )
    return BayesianFit(scaler=scaler, inference_data=inference_data)


def posterior_predictive_draws(
    fit: BayesianFit,
    frame: pd.DataFrame,
    seed: int = 42,
) -> np.ndarray:
    """Generate return draws that include parameter and observation uncertainty."""

    posterior = fit.inference_data.posterior
    intercept = posterior["intercept"].stack(sample=("chain", "draw")).values
    coefficients = posterior["coefficients"].stack(sample=("chain", "draw")).transpose(
        "sample", "feature"
    ).values
    sigma = posterior["sigma"].stack(sample=("chain", "draw")).values
    degrees_freedom = (
        posterior["degrees_freedom_offset"].stack(sample=("chain", "draw")).values + 2
    )
    predictors = fit.scaler.transform(frame[FEATURE_COLUMNS])
    conditional_mean = intercept[:, None] + coefficients @ predictors.T
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(degrees_freedom[:, None], size=conditional_mean.shape)
    return conditional_mean + sigma[:, None] * noise


def summarize_posterior_predictions(
    draws: np.ndarray,
    index: pd.Index,
    credible_mass: float = 0.90,
) -> pd.DataFrame:
    """Summarize predictive location, uncertainty, and sign probability."""

    if draws.ndim != 2 or draws.shape[1] != len(index):
        raise ValueError("draws must have shape samples by observations")
    if not 0 < credible_mass < 1:
        raise ValueError("credible_mass must lie between zero and one")
    tail = (1.0 - credible_mass) / 2.0
    return pd.DataFrame(
        {
            "posterior_mean": draws.mean(axis=0),
            "posterior_std": draws.std(axis=0, ddof=1),
            "lower": np.quantile(draws, tail, axis=0),
            "upper": np.quantile(draws, 1.0 - tail, axis=0),
            "probability_positive": (draws > 0).mean(axis=0),
        },
        index=index,
    )


def uncertainty_aware_positions(
    predictions: pd.DataFrame,
    minimum_probability: float = 0.60,
    cost_threshold: float = 0.0003,
) -> pd.Series:
    """Trade only when posterior direction and expected magnitude clear thresholds."""

    if not 0.5 <= minimum_probability < 1:
        raise ValueError("minimum_probability must lie from one half to one")
    if cost_threshold < 0:
        raise ValueError("cost_threshold cannot be negative")
    positive = (
        (predictions["probability_positive"] >= minimum_probability)
        & (predictions["posterior_mean"] > cost_threshold)
    )
    negative = (
        (predictions["probability_positive"] <= 1.0 - minimum_probability)
        & (predictions["posterior_mean"] < -cost_threshold)
    )
    positions = pd.Series(0.0, index=predictions.index, name="position")
    positions.loc[positive] = 1.0
    positions.loc[negative] = -1.0
    return positions

