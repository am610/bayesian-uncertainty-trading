"""Run deterministic and Bayesian models on real public market data."""

from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bayesian_trading.baselines import deterministic_predictions, fit_deterministic_models, forecast_metrics
from bayesian_trading.bayesian import (
    fit_bayesian_regression,
    posterior_predictive_draws,
    summarize_posterior_predictions,
    uncertainty_aware_positions,
)
from bayesian_trading.data import load_adjusted_market_data
from bayesian_trading.evaluation import interval_calibration, return_summary, strategy_returns
from bayesian_trading.features import build_market_features, chronological_partitions


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets"
OUTPUT_DIR = ROOT / "outputs"
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "^VIX"]


def select_bayesian_rule(predictions: pd.DataFrame, actual: pd.Series) -> dict[str, float]:
    candidates = []
    for probability in [0.55, 0.60, 0.65, 0.70, 0.75]:
        for threshold_bps in [0.0, 1.0, 3.0, 5.0]:
            positions = uncertainty_aware_positions(
                predictions,
                minimum_probability=probability,
                cost_threshold=threshold_bps / 10_000.0,
            )
            net = strategy_returns(positions, actual, cost_bps=3.0)["net_return"]
            summary = return_summary(net)
            score = summary["sharpe_ratio"] if np.isfinite(summary["sharpe_ratio"]) else -np.inf
            candidates.append(
                {
                    "minimum_probability": probability,
                    "threshold_bps": threshold_bps,
                    "validation_sharpe": score,
                    "validation_active_fraction": float((positions != 0).mean()),
                }
            )
    return max(candidates, key=lambda item: item["validation_sharpe"])


def deterministic_strategy(prediction: pd.Series, actual: pd.Series, threshold_bps: float) -> dict:
    positions = np.sign(prediction).where(prediction.abs() > threshold_bps / 10_000.0, 0.0)
    net = strategy_returns(positions, actual, cost_bps=3.0)["net_return"]
    return {"positions": positions, "returns": net, "summary": return_summary(net)}


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = load_adjusted_market_data(SYMBOLS, "2010-01-01", "2026-08-24")
    features = build_market_features(frames)
    parts = chronological_partitions(features)

    deterministic = fit_deterministic_models(parts["train"])
    validation_deterministic = deterministic_predictions(deterministic, parts["validation"])
    test_deterministic = deterministic_predictions(deterministic, parts["test"])

    fit = fit_bayesian_regression(parts["train"], draws=800, tune=800, chains=4, seed=42)
    combined = pd.concat([parts["validation"], parts["test"]])
    draws = posterior_predictive_draws(fit, combined, seed=42)
    posterior = summarize_posterior_predictions(draws, combined.index, credible_mass=0.90)
    validation_posterior = posterior.loc[parts["validation"].index]
    test_posterior = posterior.loc[parts["test"].index]
    validation_positions = uncertainty_aware_positions(validation_posterior, 0.70, 0.0003)
    validation_returns = strategy_returns(
        validation_positions,
        parts["validation"]["target_return"],
        cost_bps=3.0,
    )["net_return"]
    selected_rule = {
        "method": "Fixed before test evaluation",
        "minimum_probability": 0.70,
        "threshold_bps": 3.0,
        "validation_sharpe": return_summary(validation_returns)["sharpe_ratio"],
        "validation_active_fraction": float((validation_positions != 0).mean()),
    }
    bayesian_positions = uncertainty_aware_positions(
        test_posterior,
        selected_rule["minimum_probability"],
        selected_rule["threshold_bps"] / 10_000.0,
    )
    bayesian_returns = strategy_returns(
        bayesian_positions,
        parts["test"]["target_return"],
        cost_bps=3.0,
    )["net_return"]

    ridge = deterministic_strategy(
        test_deterministic["ridge"], test_deterministic["actual"], 3.0
    )
    tree = deterministic_strategy(test_deterministic["tree"], test_deterministic["actual"], 3.0)
    buy_hold = return_summary(parts["test"]["target_return"])
    diagnostics = az.summary(
        fit.inference_data,
        var_names=["intercept", "coefficients", "sigma", "degrees_freedom_offset"],
    )

    result = {
        "data_source": "Yahoo Finance adjusted daily observations",
        "symbols": SYMBOLS,
        "retrieval_cutoff": "2026-08-24",
        "train_period": [str(parts["train"].index.min().date()), str(parts["train"].index.max().date())],
        "validation_period": [str(parts["validation"].index.min().date()), str(parts["validation"].index.max().date())],
        "test_period": [str(parts["test"].index.min().date()), str(parts["test"].index.max().date())],
        "deterministic_test_forecasts": forecast_metrics(test_deterministic),
        "selected_bayesian_rule": selected_rule,
        "bayesian_calibration": interval_calibration(
            test_posterior, parts["test"]["target_return"]
        ),
        "strategy_results": {
            "bayesian_selective": return_summary(bayesian_returns),
            "ridge": ridge["summary"],
            "tree": tree["summary"],
            "buy_hold_spy": buy_hold,
        },
        "bayesian_active_fraction": float((bayesian_positions != 0).mean()),
        "mcmc_max_rhat": float(diagnostics["r_hat"].max()),
        "mcmc_min_bulk_ess": float(diagnostics["ess_bulk"].min()),
        "mcmc_divergences": int(fit.inference_data.sample_stats["diverging"].sum()),
    }
    for path in [ASSET_DIR / "real_market_results.json", OUTPUT_DIR / "real_market_results.json"]:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    fit.inference_data.to_netcdf(OUTPUT_DIR / "posterior_samples.nc")
    test_posterior.join(parts["test"]["target_return"]).to_csv(
        OUTPUT_DIR / "test_posterior_predictions.csv"
    )

    az.plot_trace(
        fit.inference_data,
        var_names=["intercept", "sigma", "degrees_freedom_offset"],
    )
    plt.gcf().set_size_inches(13, 8)
    plt.gcf().savefig(ASSET_DIR / "mcmc_trace.png", dpi=170, bbox_inches="tight")
    plt.close(plt.gcf())

    plt.style.use("default")
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    figure.patch.set_facecolor("white")
    for axis in axes.flat:
        axis.set_facecolor("white")
        axis.grid(color="#cbd5e1", alpha=0.55)
    display_index = test_posterior.index[-180:]
    axes[0, 0].plot(display_index, test_posterior.loc[display_index, "posterior_mean"], color="#54d6c7", label="Posterior mean")
    axes[0, 0].fill_between(display_index, test_posterior.loc[display_index, "lower"], test_posterior.loc[display_index, "upper"], color="#54d6c7", alpha=0.18, label="90 percent interval")
    axes[0, 0].plot(display_index, parts["test"].loc[display_index, "target_return"], color="#475569", alpha=0.65, label="Observed")
    axes[0, 0].set_title("Posterior forecasts and realized returns", loc="left", weight="bold")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].scatter(test_posterior["posterior_std"], test_posterior["posterior_mean"], c=test_posterior["probability_positive"], cmap="viridis", s=18, alpha=0.7)
    axes[0, 1].set_title("Expected return versus uncertainty", loc="left", weight="bold")
    axes[0, 1].set_xlabel("Posterior standard deviation")
    axes[0, 1].set_ylabel("Posterior expected return")

    wealth_series = {
        "Bayesian selective": (1 + bayesian_returns).cumprod(),
        "Ridge": (1 + ridge["returns"]).cumprod(),
        "Tree": (1 + tree["returns"]).cumprod(),
        "Buy and hold SPY": (1 + parts["test"]["target_return"]).cumprod(),
    }
    for label, wealth in wealth_series.items():
        axes[1, 0].plot(wealth, label=label)
    axes[1, 0].set_title("Untouched test wealth", loc="left", weight="bold")
    axes[1, 0].legend(frameon=False)

    model_names = list(result["strategy_results"])
    sharpes = [result["strategy_results"][name]["sharpe_ratio"] for name in model_names]
    axes[1, 1].bar(model_names, sharpes, color=["#54d6c7", "#7aa2ff", "#f4b942", "#ff8a80"])
    axes[1, 1].axhline(0, color="#475569", linewidth=0.8)
    axes[1, 1].set_title("Test Sharpe comparison", loc="left", weight="bold")
    axes[1, 1].tick_params(axis="x", rotation=20)
    figure.suptitle("Bayesian uncertainty aware return prediction", fontsize=21, weight="bold", x=0.06, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    for path in [ASSET_DIR / "real_market_dashboard.png", OUTPUT_DIR / "real_market_dashboard.png"]:
        figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
