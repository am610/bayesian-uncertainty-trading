"""Forecast calibration and selective trading evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def strategy_returns(
    positions: pd.Series,
    future_returns: pd.Series,
    cost_bps: float = 3.0,
) -> pd.DataFrame:
    """Apply close time decisions to following day returns and turnover costs."""

    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    positions, future_returns = positions.align(future_returns, join="inner")
    turnover = positions.diff().abs().fillna(positions.abs())
    gross = positions * future_returns
    cost = turnover * cost_bps / 10_000.0
    return pd.DataFrame({"gross_return": gross, "cost": cost, "net_return": gross - cost})


def return_summary(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """Summarize annual return, risk, drawdown, and risk adjusted performance."""

    clean = returns.dropna().astype(float)
    wealth = (1.0 + clean).cumprod()
    years = len(clean) / periods_per_year
    annual_return = float(wealth.iloc[-1] ** (1 / years) - 1) if wealth.iloc[-1] > 0 else np.nan
    volatility = float(clean.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float(clean.mean() / clean.std(ddof=1) * np.sqrt(periods_per_year)) if clean.std(ddof=1) > 0 else np.nan
    drawdown = wealth / wealth.cummax() - 1.0
    return {
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "sharpe_ratio": sharpe,
        "maximum_drawdown": float(drawdown.min()),
        "ending_wealth": float(wealth.iloc[-1]),
    }


def interval_calibration(
    predictions: pd.DataFrame,
    actual: pd.Series,
) -> dict[str, float]:
    """Measure predictive interval coverage and width."""

    joined = predictions.join(actual.rename("actual"), how="inner")
    covered = (joined["actual"] >= joined["lower"]) & (joined["actual"] <= joined["upper"])
    return {
        "interval_coverage": float(covered.mean()),
        "average_interval_width": float((joined["upper"] - joined["lower"]).mean()),
        "mean_absolute_error": float((joined["posterior_mean"] - joined["actual"]).abs().mean()),
        "direction_accuracy": float(
            (np.sign(joined["posterior_mean"]) == np.sign(joined["actual"])).mean()
        ),
    }

