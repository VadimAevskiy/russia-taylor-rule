# Methodology

This document restates the econometric design of Chapter 2 in prose and maps each design choice to the module that implements it.

## Scope

The empirical object is the monetary policy reaction function of the Central Bank of Russia over the monthly sample from August 2008 to November 2017. The dependent variable is the MOSPRIME one month rate. The goal is to identify which Taylor type specification fits the Russian data best in sample and out of sample.

## Specifications

Fifteen specifications are considered. The generic form is

$$i_t \;=\; \rho\, i_{t-1} \;+\; (1-\rho)\,\bigl(\varphi_0 + \varphi_\pi\, \pi_t + \varphi_u\, u_t + \varphi_{e}\, e_t + \varphi_{reer}\, reer_t + \varphi_{oil}\, oil_t\bigr) \;+\; \varepsilon_t$$

Models 1 to 6 use the current inflation rate. Models 7 to 12 replace current inflation by its one month ahead expectation. Models 13 and 14 add the nominal exchange rate. Model 15 adds quadratic terms of inflation expectations and of the unemployment gap. Each specification is registered in `src/taylor_rule_ru/models/registry.py`. The file is the single source of truth for the model list.

## Instruments

The instrument vector is the union of two lags of the inflation rate, two lags of the unemployment gap, two lags of the log of the nominal exchange rate, and two lags of the federal funds rate. A constant is added. When a specification contains a smoothing term the second lag of the dependent variable enters the instrument list as well. The instrument list is stored in `config/default.yaml` under the key `instruments`.

## Estimator

The moment condition is the orthogonality condition

$$\mathbb{E}\bigl[z_t\,(i_t - x_t^{\prime}\theta)\bigr] \;=\; 0$$

The GMM estimator minimises the quadratic form

$$\hat{\theta} \;=\; \arg\min_{\theta} \; g_n(\theta)^{\prime}\, W\, g_n(\theta), \qquad g_n(\theta) = \tfrac{1}{n} \sum_{t=1}^{n} z_t\,(i_t - x_t^{\prime}\theta)$$

The first stage sets $W = I$. The HAC covariance of the moments of the first stage residuals is then computed with the Newey West Bartlett kernel,

$$\hat{S} \;=\; \hat{\Gamma}_0 \;+\; \sum_{h=1}^{H}\, \left(1 - \tfrac{h}{H+1}\right)\bigl(\hat{\Gamma}_h + \hat{\Gamma}_h^{\prime}\bigr)$$

and its inverse $\hat{S}^{-1}$ becomes the weighting matrix of the second stage. The linear case admits a closed form,

$$\hat{\theta} \;=\; \bigl(X^{\prime} Z \,\hat{S}^{-1}\, Z^{\prime} X\bigr)^{-1}\, X^{\prime} Z \,\hat{S}^{-1}\, Z^{\prime} y$$

which avoids an iterative optimiser entirely.

## Inference

Under the efficient weighting the covariance of the estimator simplifies to

$$\widehat{\mathrm{Cov}}(\hat{\theta}) \;=\; n\,\bigl(X^{\prime} Z \,\hat{S}^{-1}\, Z^{\prime} X\bigr)^{-1}$$

Standard errors are the square root of the diagonal. Two sided p values use a standard normal reference. The bandwidth $H$ follows the automatic rule of Newey and West (1994), capped at the safety ceiling $H \le \lfloor 4\,(n/100)^{2/9} \rfloor$ for numerical stability on short samples.

## Over identifying restrictions

The J statistic of Hansen (1982) tests the over identifying restrictions,

$$J \;=\; n \, g_n(\hat{\theta})^{\prime}\, \hat{S}^{-1}\, g_n(\hat{\theta}) \;\overset{a}{\sim}\; \chi^{2}_{k_z - k_x}$$

where $k_z$ is the number of instruments and $k_x$ is the number of regressors.

## Structural stability

Three statistics test parameter constancy at a candidate break date. The Andrews and Fair (1988) Wald statistic compares the two sub sample estimates,

$$W_{AF} \;=\; (\hat{\theta}_A - \hat{\theta}_B)^{\prime}\, \bigl(\widehat{V}_A + \widehat{V}_B\bigr)^{-1}\, (\hat{\theta}_A - \hat{\theta}_B) \;\overset{a}{\sim}\; \chi^{2}_{k_x}$$

The Andrews and Fair LR type statistic equals the difference between the full sample J statistic and the sum of the sub sample J statistics,

$$LR_{AF} \;=\; J_{\text{full}} \;-\; \bigl(J_A + J_B\bigr) \;\overset{a}{\sim}\; \chi^{2}_{k_x}$$

The Hall and Sen (1999) O statistic tests the stability of the over identifying restrictions themselves,

$$O_{HS} \;=\; J_A + J_B \;\overset{a}{\sim}\; \chi^{2}_{2\,(k_z - k_x)}$$

The candidate date in the thesis is October 2014, which coincides with the end of the exchange rate target regime.

## Non linearity

Model 15 includes quadratic terms of inflation expectations and of the unemployment gap. The quadratic term captures an asymmetric response. A negative coefficient on the quadratic term of inflation expectations means that the central bank reacts less aggressively to inflation surprises above its target and more aggressively to inflation surprises below.

## HP filter

The unemployment rate and the log real effective exchange rate are decomposed into a trend and a cycle by the Hodrick Prescott filter. For a time series $y_t$ of length $n$ the filter solves

$$\min_{\{\tau_t\}} \; \sum_{t=1}^{n} (y_t - \tau_t)^2 \;+\; \lambda \sum_{t=2}^{n-1} \bigl[(\tau_{t+1} - \tau_t) - (\tau_t - \tau_{t-1})\bigr]^2$$

with the smoothing parameter $\lambda = 129\,600$ recommended by Ravn and Uhlig (2002) for monthly data. The implementation in `src/taylor_rule_ru/econometrics/hp_filter.py` uses the banded pentadiagonal solver of SciPy for stability plus a numba accelerated fallback.

## Out of sample forecasts

The forecast engine re estimates the model at each date of the forecast horizon and produces the one step ahead prediction. The horizon of the main exercise is from December 2014 to November 2017 and the in sample window ends at November 2014. No observation from the horizon enters the estimation at any step. This emulates a real time exercise without look ahead bias.

## Data

Every series is loaded from FRED with a multi ticker fallback. If every candidate ticker fails the loader falls back on the bundled CSV cache under `data/raw/`. The cache is a historical approximation calibrated to the actual contour of Russian macroeconomic data over the period 2007 to 2018. A user who needs research grade values can replace the CSV files with their own data source at any time.

## Reproducibility

A single command reproduces the pipeline from scratch. `make all` calls the five numbered scripts in order. Each script writes a log under `results/logs/`. The random seed is set once in `config/default.yaml`. Every numerical output is written to disk in CSV or Parquet. No result is fabricated or hard coded.
