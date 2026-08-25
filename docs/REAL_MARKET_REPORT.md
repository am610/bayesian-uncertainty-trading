# Real Market Bayesian Baseline

## Research question

Does posterior uncertainty help a return model abstain from weak decisions and improve trading outcomes relative to deterministic baselines?

## Data

The target is the following daily adjusted return of SPY. Predictors include recent SPY return, momentum, volatility, volume, and drawdown, plus daily context from QQQ, IWM, TLT, GLD, and VIX.

Yahoo Finance is the public source. The retrieval cutoff is August 24, 2026. Training ends in January 2020, validation ends in May 2023, and all later observations form the untouched test period.

## Bayesian model

The first Bayesian baseline is a robust linear regression with Student t observation noise. Feature coefficients receive weak normal priors, scale receives a half normal prior, and the tail parameter is inferred from the data.

Four chains contain 800 retained samples each after 800 tuning iterations. Maximum R hat is 1.002, minimum bulk effective sample size exceeds 2300, and no divergent transitions occur.

## Calibration

The nominal 90 percent posterior predictive interval covers 89.3 percent of test returns. Its average width is 2.77 percent. Posterior mean direction accuracy is 56.0 percent.

## Trading rule

The model uses a fixed rule chosen before the final test evaluation. It requires 70 percent posterior directional probability and an expected return magnitude above three basis points.

The rule is active on 17.7 percent of validation observations but only 2.5 percent of test observations. This sharp decline is evidence of distribution change and deserves direct investigation.

## Initial results

After three basis points per position change, the Bayesian selective strategy has a 4.64 percent annual return, 7.46 percent volatility, a 0.64 Sharpe estimate, and a 7.55 percent maximum drawdown.

Ridge regression has a 0.13 Sharpe estimate. The tree model has a negative 0.22 estimate. Buy and hold SPY has a 1.42 estimate and substantially higher market exposure.

## Interpretation

The Bayesian rule outperforms the two deterministic trading baselines in this test window, but it does not outperform passive SPY. Its low activity means the estimate may depend on a small number of decisions. No claim of persistent profitability is justified yet.

## Robustness analysis

The fixed rule makes 26 position changes and is active on 21 test days. A stationary block bootstrap produces a 95 percent Sharpe interval from 0.08 to 1.39. About 98.1 percent of bootstrap samples have a positive Sharpe estimate.

Results remain positive across the reported confidence thresholds and linear cost scenarios, but the magnitude changes materially. This sensitivity is reported rather than used to replace the validation selected rule.

The nominal 90 percent predictive interval covers 96.4 percent of low VIX observations, 91.6 percent of middle VIX observations, and only 80.0 percent of high VIX observations. Trading activity is zero in the low and middle VIX groups and 7.6 percent in the high VIX group.

The strategy therefore trades primarily in the regime where its uncertainty intervals are least well calibrated. This is the central limitation of the current Bayesian model.

## Conclusion

Posterior abstention improves results relative to deterministic trading baselines in this sample, and block bootstrap estimates are encouraging. However, conditional miscalibration during high volatility prevents a reliability claim. The next modeling extension should allow volatility dependent observation scale or dynamic coefficients.
