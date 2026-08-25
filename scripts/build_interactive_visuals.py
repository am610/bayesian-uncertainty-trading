"""Create animated and three dimensional posterior visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
ASSET_DIR = ROOT / "docs" / "assets"


def build_uncertainty_surface() -> None:
    expected_bps = np.linspace(-20, 20, 81)
    uncertainty_bps = np.linspace(1, 30, 70)
    expected_grid, uncertainty_grid = np.meshgrid(expected_bps, uncertainty_bps)
    probability_positive = norm.cdf(expected_grid / uncertainty_grid)
    confidence = np.maximum(probability_positive, 1.0 - probability_positive)

    figure = go.Figure(
        data=[
            go.Surface(
                x=expected_grid,
                y=uncertainty_grid,
                z=confidence,
                colorscale="Viridis",
                colorbar={"title": "Directional confidence"},
                contours={"z": {"show": True, "start": 0.5, "end": 1.0, "size": 0.05}},
            )
        ]
    )
    figure.update_layout(
        title="Posterior confidence surface",
        template="plotly_white",
        scene={
            "xaxis_title": "Expected next day return in basis points",
            "yaxis_title": "Posterior uncertainty in basis points",
            "zaxis_title": "Directional confidence",
            "camera": {"eye": {"x": 1.55, "y": 1.45, "z": 1.0}},
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 55},
    )
    for path in [ASSET_DIR / "uncertainty_surface_3d.html", OUTPUT_DIR / "uncertainty_surface_3d.html"]:
        figure.write_html(path, include_plotlyjs="cdn", full_html=True)


def build_forecast_animation() -> None:
    predictions = pd.read_csv(
        OUTPUT_DIR / "test_posterior_predictions.csv",
        index_col=0,
        parse_dates=True,
    ).tail(260)
    dates = predictions.index
    frames = []
    frame_locations = list(range(40, len(predictions), 4))
    for location in frame_locations:
        visible = predictions.iloc[: location + 1]
        frames.append(
            go.Frame(
                name=str(location),
                data=[
                    go.Scatter(x=visible.index, y=visible["target_return"] * 100, mode="lines", line={"color": "#9fb3c8", "width": 1}, name="Observed return"),
                    go.Scatter(x=visible.index, y=visible["posterior_mean"] * 100, mode="lines", line={"color": "#54d6c7", "width": 2}, name="Posterior mean"),
                    go.Scatter(x=visible.index, y=visible["upper"] * 100, mode="lines", line={"color": "rgba(84,214,199,0.2)", "width": 0}, showlegend=False),
                    go.Scatter(x=visible.index, y=visible["lower"] * 100, mode="lines", fill="tonexty", fillcolor="rgba(84,214,199,0.16)", line={"color": "rgba(84,214,199,0.2)", "width": 0}, name="90 percent interval"),
                ],
            )
        )
    initial = predictions.iloc[:41]
    figure = go.Figure(
        data=[
            go.Scatter(x=initial.index, y=initial["target_return"] * 100, mode="lines", line={"color": "#9fb3c8", "width": 1}, name="Observed return"),
            go.Scatter(x=initial.index, y=initial["posterior_mean"] * 100, mode="lines", line={"color": "#54d6c7", "width": 2}, name="Posterior mean"),
            go.Scatter(x=initial.index, y=initial["upper"] * 100, mode="lines", line={"width": 0}, showlegend=False),
            go.Scatter(x=initial.index, y=initial["lower"] * 100, mode="lines", fill="tonexty", fillcolor="rgba(84,214,199,0.16)", line={"width": 0}, name="90 percent interval"),
        ],
        frames=frames,
    )
    figure.update_layout(
        title="Animated walk forward posterior forecast",
        template="plotly_white",
        xaxis={"title": "Decision date", "range": [dates.min(), dates.max()]},
        yaxis={"title": "Next day return in percent", "range": [-5, 5]},
        updatemenus=[
            {
                "type": "buttons",
                "buttons": [
                    {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 90, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True}]},
                    {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                ],
            }
        ],
    )
    for path in [ASSET_DIR / "animated_posterior_forecast.html", OUTPUT_DIR / "animated_posterior_forecast.html"]:
        figure.write_html(path, include_plotlyjs="cdn", full_html=True)


if __name__ == "__main__":
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_uncertainty_surface()
    build_forecast_animation()
    print("Created interactive uncertainty surface and animated posterior forecast")
