# Bayesian Uncertainty Trading

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/am610/bayesian-uncertainty-trading/blob/main/notebooks/01_bayesian_uncertainty_trading.ipynb)

[Open the interactive research gallery](https://am610.github.io/bayesian-uncertainty-trading/)

Can calibrated predictive uncertainty improve return forecasts and trading decisions during changing market conditions?

This project compares deterministic and Bayesian return models using chronological evaluation. The strategy may abstain when expected return is too small relative to posterior uncertainty and implementation costs.

![Real market Bayesian dashboard](docs/assets/real_market_dashboard.png)

## First real market result

The study uses adjusted daily observations for SPY, QQQ, IWM, TLT, GLD, and VIX from Yahoo Finance. The model predicts the following SPY return using information available at the current close.

Four MCMC chains produced 3200 retained posterior draws. Maximum R hat is 1.002, minimum bulk effective sample size exceeds 2300, and no divergences occurred. The 90 percent predictive interval covers 89.3 percent of untouched test observations.

The fixed rule requires at least 70 percent posterior directional probability and an expected return larger than three basis points. During the test period it is active on 2.5 percent of days. Its test Sharpe estimate is 0.64, compared with 0.13 for ridge regression and negative 0.22 for the tree model. Buy and hold SPY remains much stronger at 1.42.

This result is preliminary. Sparse activity, one historical test window, and validation based rule selection require further robustness analysis.

## Interactive visuals

The previews below open the fully interactive versions. The live charts support playback, rotation, zoom, and hover inspection.

### Animated posterior forecast

[![Animated posterior forecast preview](docs/assets/animated_posterior_forecast_preview.gif)](https://am610.github.io/bayesian-uncertainty-trading/assets/animated_posterior_forecast.html)

[Open the live animated forecast](https://am610.github.io/bayesian-uncertainty-trading/assets/animated_posterior_forecast.html)

### Three dimensional uncertainty surface

[![Three dimensional uncertainty surface preview](docs/assets/uncertainty_surface_3d_preview.png)](https://am610.github.io/bayesian-uncertainty-trading/assets/uncertainty_surface_3d.html)

[Open the live uncertainty surface](https://am610.github.io/bayesian-uncertainty-trading/assets/uncertainty_surface_3d.html)

### MCMC diagnostics

![MCMC trace plot](docs/assets/mcmc_trace.png)

## Robustness result

![Uncertainty robustness dashboard](docs/assets/robustness_dashboard.png)

The fixed rule makes 26 position changes and is active on 21 test days. A stationary block bootstrap produces a 95 percent Sharpe interval from 0.08 to 1.39, with 98.1 percent of samples above zero.

The important limitation is conditional calibration. The nominal 90 percent interval covers 96.4 percent of low VIX observations and 91.6 percent of middle VIX observations, but only 80.0 percent of high VIX observations. All trading activity occurs during high VIX periods. The model therefore acts only where its uncertainty is least well calibrated.

This finding prevents the project from presenting the positive point estimate as sufficient evidence of reliability.

## Planned evidence

1. Linear and nonlinear deterministic baselines
2. Bayesian regression sampled with MCMC
3. Posterior predictive calibration
4. Selective trading based on uncertainty
5. Distribution shift and market regime analysis
6. MCMC trace and posterior plots
7. Animated walk forward forecasts
8. Interactive three dimensional uncertainty surfaces

## Research principle

Forecast accuracy alone is not the objective. A useful model must know when its evidence is weak and translate uncertainty into better economic decisions.

## Data periods

1. Training from March 2010 through January 2020
2. Validation from January 2020 through May 2023
3. Untouched test from May 2023 through August 2026

Synthetic data are used only in automated software tests. All reported financial findings use the public market observations described above.
