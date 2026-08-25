"""Evaluate uncertainty decisions under costs, regimes, and distribution shift."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bayesian_trading.bayesian import uncertainty_aware_positions
from bayesian_trading.data import load_adjusted_market_data
from bayesian_trading.evaluation import interval_calibration, return_summary, strategy_returns
from bayesian_trading.features import FEATURE_COLUMNS, build_market_features, chronological_partitions
from bayesian_trading.robustness import stationary_block_bootstrap, standardized_mean_shift


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets"
OUTPUT_DIR = ROOT / "outputs"
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "^VIX"]


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def main() -> None:
    predictions = pd.read_csv(
        OUTPUT_DIR / "test_posterior_predictions.csv",
        index_col=0,
        parse_dates=True,
    )
    actual = predictions["target_return"]
    base_results = json.loads((OUTPUT_DIR / "real_market_results.json").read_text())
    selected_probability = float(base_results["selected_bayesian_rule"]["minimum_probability"])

    sensitivity = []
    for probability in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        for cost_bps in [0.0, 1.0, 3.0, 5.0, 10.0]:
            positions = uncertainty_aware_positions(predictions, probability, 0.0)
            net = strategy_returns(positions, actual, cost_bps)["net_return"]
            sensitivity.append(
                {
                    "minimum_probability": probability,
                    "cost_bps": cost_bps,
                    "active_fraction": float((positions != 0).mean()),
                    "trade_count": int((positions.diff().fillna(positions).abs() > 0).sum()),
                    **return_summary(net),
                }
            )
    sensitivity_table = pd.DataFrame(sensitivity)

    base_positions = uncertainty_aware_positions(predictions, selected_probability, 0.0)
    base_returns = strategy_returns(base_positions, actual, 3.0)["net_return"]
    bootstrap = stationary_block_bootstrap(base_returns, samples=3000, expected_block_length=20)

    frames = load_adjusted_market_data(SYMBOLS, "2010-01-01", "2026-08-24")
    features = build_market_features(frames)
    parts = chronological_partitions(features)
    shift = standardized_mean_shift(parts["train"][FEATURE_COLUMNS], parts["test"][FEATURE_COLUMNS])

    test_context = parts["test"].loc[predictions.index]
    volatility_regime = pd.qcut(test_context["vix_level"], 3, labels=["Low VIX", "Middle VIX", "High VIX"])
    regime_records = []
    for regime in volatility_regime.cat.categories:
        regime_index = volatility_regime.index[volatility_regime == regime]
        calibration = interval_calibration(predictions.loc[regime_index], actual.loc[regime_index])
        regime_returns = base_returns.loc[regime_index]
        regime_records.append(
            {
                "regime": str(regime),
                "observations": len(regime_index),
                "active_fraction": float((base_positions.loc[regime_index] != 0).mean()),
                **calibration,
                **return_summary(regime_returns),
            }
        )
    regime_table = pd.DataFrame(regime_records)

    result = {
        "selected_probability": selected_probability,
        "base_trade_count": int((base_positions.diff().fillna(base_positions).abs() > 0).sum()),
        "base_active_days": int((base_positions != 0).sum()),
        "base_active_fraction": float((base_positions != 0).mean()),
        "bootstrap_sharpe_interval_95": [
            float(bootstrap["sharpe_ratio"].quantile(0.025)),
            float(bootstrap["sharpe_ratio"].quantile(0.975)),
        ],
        "bootstrap_probability_positive_sharpe": float((bootstrap["sharpe_ratio"] > 0).mean()),
        "largest_standardized_feature_shifts": shift.abs().sort_values(ascending=False).head(6).to_dict(),
        "volatility_regimes": regime_table.to_dict(orient="records"),
    }
    result = json_safe(result)
    for path in [ASSET_DIR / "robustness_results.json", OUTPUT_DIR / "robustness_results.json"]:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    sensitivity_table.to_csv(ASSET_DIR / "threshold_cost_sensitivity.csv", index=False)
    sensitivity_table.to_csv(OUTPUT_DIR / "threshold_cost_sensitivity.csv", index=False)
    regime_table.to_csv(ASSET_DIR / "volatility_regime_results.csv", index=False)

    plt.style.use("default")
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    figure.patch.set_facecolor("white")
    for axis in axes.flat:
        axis.set_facecolor("white")
        axis.grid(color="#cbd5e1", alpha=0.55)

    for cost_bps, group in sensitivity_table.groupby("cost_bps"):
        axes[0, 0].plot(group["minimum_probability"], group["sharpe_ratio"], marker="o", label=f"{cost_bps:g} bps")
    axes[0, 0].axhline(0, color="#475569", linewidth=0.8)
    axes[0, 0].set_title("Confidence and cost sensitivity", loc="left", weight="bold")
    axes[0, 0].set_xlabel("Minimum directional probability")
    axes[0, 0].set_ylabel("Test Sharpe ratio")
    axes[0, 0].legend(frameon=False, ncol=2)

    axes[0, 1].hist(bootstrap["sharpe_ratio"].dropna(), bins=45, color="#54d6c7", alpha=0.85)
    axes[0, 1].axvline(0, color="#475569", linewidth=1)
    axes[0, 1].set_title("Block bootstrap Sharpe distribution", loc="left", weight="bold")
    axes[0, 1].set_xlabel("Sharpe ratio")

    shift_plot = shift.abs().sort_values().tail(8)
    axes[1, 0].barh(shift_plot.index, shift_plot.values, color="#7aa2ff")
    axes[1, 0].set_title("Training to test feature shift", loc="left", weight="bold")
    axes[1, 0].set_xlabel("Absolute standardized mean change")

    axes[1, 1].bar(regime_table["regime"], regime_table["interval_coverage"], color=["#f4b942", "#54d6c7", "#ff8a80"])
    axes[1, 1].axhline(0.90, color="#475569", linestyle=":", label="Nominal coverage")
    axes[1, 1].set_ylim(0.75, 1.0)
    axes[1, 1].set_title("Predictive coverage by volatility regime", loc="left", weight="bold")
    axes[1, 1].set_ylabel("Interval coverage")
    axes[1, 1].legend(frameon=False)

    figure.suptitle("Uncertainty robustness and distribution shift", fontsize=21, weight="bold", x=0.06, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    for path in [ASSET_DIR / "robustness_dashboard.png", OUTPUT_DIR / "robustness_dashboard.png"]:
        figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
