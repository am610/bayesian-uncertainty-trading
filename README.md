# Bayesian Uncertainty Trading

Can calibrated predictive uncertainty improve return forecasts and trading decisions during changing market conditions?

This project compares deterministic and Bayesian return models using chronological evaluation. The strategy may abstain when expected return is too small relative to posterior uncertainty and implementation costs.

![Real market Bayesian dashboard](docs/assets/real_market_dashboard.png)

## First real market result

The study uses adjusted daily observations for SPY, QQQ, IWM, TLT, GLD, and VIX from Yahoo Finance. The model predicts the following SPY return using information available at the current close.

Four MCMC chains produced 3200 retained posterior draws. Maximum R hat is 1.003, minimum bulk effective sample size exceeds 2100, and no divergences occurred. The 90 percent predictive interval covers 89.6 percent of untouched test observations.

The validation selected rule requires at least 70 percent posterior directional probability. During the test period it trades on only 2.4 percent of days. Its test Sharpe estimate is 0.65, compared with 0.13 for ridge regression and negative 0.22 for the tree model. Buy and hold SPY remains much stronger at 1.42.

This result is preliminary. Sparse activity, one historical test window, and validation based rule selection require further robustness analysis.

## Interactive visuals

1. [Animated posterior forecast](docs/assets/animated_posterior_forecast.html)
2. [Interactive three dimensional uncertainty surface](docs/assets/uncertainty_surface_3d.html)
3. [MCMC trace plot](docs/assets/mcmc_trace.png)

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
