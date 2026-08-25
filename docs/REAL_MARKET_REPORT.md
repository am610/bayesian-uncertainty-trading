# Real Market Bayesian Baseline

## Research question

Does posterior uncertainty help a return model abstain from weak decisions and improve trading outcomes relative to deterministic baselines?

## Data

The target is the following daily adjusted return of SPY. Predictors include recent SPY return, momentum, volatility, volume, and drawdown, plus daily context from QQQ, IWM, TLT, GLD, and VIX.

Yahoo Finance is the public source. The retrieval cutoff is August 24, 2026. Training ends in January 2020, validation ends in May 2023, and all later observations form the untouched test period.

## Bayesian model

The first Bayesian baseline is a robust linear regression with Student t observation noise. Feature coefficients receive weak normal priors, scale receives a half normal prior, and the tail parameter is inferred from the data.

Four chains contain 800 retained samples each after 800 tuning iterations. Maximum R hat is 1.003, minimum bulk effective sample size exceeds 2100, and no divergent transitions occur.

## Calibration

The nominal 90 percent posterior predictive interval covers 89.5 percent of test returns. Its average width is 2.78 percent. Posterior mean direction accuracy is 56.5 percent.

## Trading rule

The model trades only when posterior directional probability and expected magnitude pass validation selected thresholds. Validation selects a 65 percent directional probability requirement and no additional expected return threshold beyond the separately applied transaction cost.

The rule is active on 29.1 percent of validation observations but only 9.1 percent of test observations. This sharp decline is evidence of distribution change and deserves direct investigation.

## Initial results

After three basis points per position change, the Bayesian selective strategy has a 4.90 percent annual return, 9.16 percent volatility, a 0.57 Sharpe estimate, and a 12.11 percent maximum drawdown.

Ridge regression has a 0.13 Sharpe estimate. The tree model has a negative 0.22 estimate. Buy and hold SPY has a 1.42 estimate and substantially higher market exposure.

## Interpretation

The Bayesian rule outperforms the two deterministic trading baselines in this test window, but it does not outperform passive SPY. Its low activity means the estimate may depend on a small number of decisions. No claim of persistent profitability is justified yet.

The next analysis will measure trade count, posterior calibration by regime, sensitivity to probability thresholds and costs, block bootstrap uncertainty, and performance under explicit distribution shift.
