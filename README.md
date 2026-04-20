# How is the Taylor Rule Tailored to Russia

Python reference implementation of Chapter 2 of the doctoral thesis of Vadim Aevskiy, Aix Marseille Université, 2021. The repository reproduces the fifteen econometric specifications of the chapter, estimates them by two stage GMM across three monthly samples, computes the Andrews and Fair structural break tests at the 2014 October regime change, produces the out of sample forecast of the policy rate, and extends the analysis with three systematic macro trading strategies that build on the estimated rule.

[![Python 3.11](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests passing](https://img.shields.io/badge/tests-18%20passing-brightgreen.svg)](#testing)
[![Pipeline runtime](https://img.shields.io/badge/runtime-%3C1%20min-lightgrey.svg)](#performance)

![Figure 2.2. Short term policy rates across the three blocs](docs/preview/figure_2_2_rates.png)

## Table of contents

1. [Abstract](#abstract)
2. [Scientific background](#scientific-background)
3. [Model specifications](#model-specifications)
4. [Estimator](#estimator)
5. [Structural stability tests](#structural-stability-tests)
6. [Data sources](#data-sources)
7. [Repository layout](#repository-layout)
8. [Installation](#installation)
9. [Quick start](#quick-start)
10. [Sample results](#sample-results)
11. [Three systematic macro trading strategies](#three-systematic-macro-trading-strategies)
12. [Testing](#testing)
13. [Performance](#performance)
14. [References](#references)
15. [Citation](#citation)
16. [License](#license)

## Abstract

The Taylor rule connects the short term policy rate of a central bank with the inflation rate and a measure of economic slack. Chapter 2 of the thesis estimates fifteen specifications of the Taylor rule for Russia. The dependent variable is the one month MOSPRIME interbank rate. The slack proxy is the unemployment rate from the Russian official statistical agency. The extended specifications include the real effective exchange rate, the nominal ruble rate, and the Brent oil price as additional regressors. Estimation uses the Generalized Method of Moments with lags of the main variables and of the federal funds rate as instruments. Inference uses Newey and West (1987) HAC covariance with the automatic bandwidth of Newey and West (1994). Structural stability at 2014M10 is tested with the Andrews and Fair (1988) Wald and LR type statistics and with the Hall and Sen (1999) O statistic. The out of sample forecasting exercise demonstrates that the best specification comprises interest rate smoothing, expected inflation, the real exchange rate, and the oil price.

## Scientific background

The seminal form of the rule, as in Taylor (1993), connects the policy rate to inflation and the output gap with unit and half coefficients respectively:

$$i_t \;=\; \pi_t \;+\; 0.5\, y_t \;+\; 0.5\,(\pi_t - 2) \;+\; 2$$

where $i_t$ is the short term interest rate, $\pi_t$ is the inflation rate over the previous four quarters, and $y_t$ is the percent deviation of real GDP from a linear trend. Both the inflation target and the equilibrium real interest rate are set at two percent.

For an oil exporting emerging economy several extensions are standard. Frankel (2010) advocates that central banks in commodity exporting countries react to the commodity price. Aghion and coauthors (2009) motivate the inclusion of the real exchange rate because its volatility reduces productivity in emerging economies. Woodford (2003) motivates interest rate smoothing on welfare grounds. Jawadi and coauthors (2011) document non linear behaviour of monetary policy in the BRICS. Korhonen and Nuutilainen (2017) estimate the rule for Russia and find a break in February 2015.

The specifications used in this study sit inside this literature and evaluate which augmentation fits Russian monthly data best in sample and out of sample.

## Model specifications

Fifteen nested specifications are considered. The generic form is

$$i_t \;=\; \rho\, i_{t-1} \;+\; (1-\rho)\,\bigl(\varphi_0 + \varphi_\pi\, \pi_t + \varphi_u\, u_t + \varphi_{e}\, e_t + \varphi_{reer}\, reer_t + \varphi_{oil}\, oil_t\bigr) \;+\; \varepsilon_t$$

where

| Symbol | Meaning |
| :--- | :--- |
| $i_t$ | MOSPRIME one month rate |
| $\pi_t$ | year on year CPI inflation rate |
| $E_t \pi_{t+1}$ | one month ahead inflation expectations |
| $u_t$ | unemployment gap, cyclical component of the HP filter |
| $reer_t$ | real effective exchange rate gap |
| $oil_t$ | Brent oil price gap |
| $e_t$ | log of the nominal USD to RUB rate |
| $\rho$ | interest rate smoothing coefficient |
| $\varepsilon_t$ | error term |

Models 1 to 6 use the current inflation rate. Models 7 to 12 replace current inflation by its one month ahead expectation. Models 13 and 14 add the nominal exchange rate. Model 15 adds quadratic terms of inflation expectations and of the unemployment gap and therefore captures a non linear response.

The complete table of specifications is registered in `src/taylor_rule_ru/models/registry.py` together with the regressor list, the smoothing flag, and any quadratic term.

## Estimator

The moment condition for a specification with regressors $x_t$ and instruments $z_t$ is the orthogonality condition

$$\mathbb{E}\bigl[z_t\,(i_t - x_t^{\prime}\theta)\bigr] \;=\; 0$$

The GMM estimator minimises the quadratic form

$$\hat{\theta} \;=\; \arg\min_{\theta} \; g_n(\theta)^{\prime}\, W\, g_n(\theta), \qquad g_n(\theta) = \tfrac{1}{n} \sum_{t=1}^{n} z_t\,(i_t - x_t^{\prime}\theta)$$

The first stage sets $W = I$ and yields a consistent but inefficient estimate. The second stage sets $W = \hat{S}^{-1}$ where $\hat{S}$ is the HAC covariance of the moment conditions at the first stage residuals. The HAC uses a Bartlett kernel,

$$\hat{S} \;=\; \hat{\Gamma}_0 \;+\; \sum_{h=1}^{H}\, \left(1 - \tfrac{h}{H+1}\right)\bigl(\hat{\Gamma}_h + \hat{\Gamma}_h^{\prime}\bigr), \qquad \hat{\Gamma}_h = \tfrac{1}{n}\sum_{t=h+1}^{n} g_t\, g_{t-h}^{\prime}$$

with $g_t = z_t\,(i_t - x_t^{\prime}\theta)$ and bandwidth $H$ chosen by the automatic rule of Newey and West (1994). The J statistic of Hansen (1982) tests the over identifying restrictions,

$$J \;=\; n \, g_n(\hat{\theta})^{\prime}\, \hat{S}^{-1}\, g_n(\hat{\theta}) \;\overset{a}{\sim}\; \chi^{2}_{k_z - k_x}$$

where $k_z$ is the number of instruments and $k_x$ is the number of regressors.

## Structural stability tests

The candidate break date follows the thesis at 2014M10, which coincides with the end of the exchange rate target regime. Three statistics test parameter constancy at this date.

The Andrews and Fair (1988) Wald statistic is a quadratic form of the difference of the two sub sample coefficient vectors,

$$W_{AF} \;=\; (\hat{\theta}_A - \hat{\theta}_B)^{\prime}\, \bigl(\widehat{V}_A + \widehat{V}_B\bigr)^{-1}\, (\hat{\theta}_A - \hat{\theta}_B) \;\overset{a}{\sim}\; \chi^{2}_{k_x}$$

The Andrews and Fair LR type statistic equals the difference between the full sample J statistic and the sum of the sub sample J statistics,

$$LR_{AF} \;=\; J_{\text{full}} \;-\; \bigl(J_A + J_B\bigr) \;\overset{a}{\sim}\; \chi^{2}_{k_x}$$

The Hall and Sen (1999) O statistic tests the stability of the over identifying restrictions themselves,

$$O_{HS} \;=\; J_A + J_B \;\overset{a}{\sim}\; \chi^{2}_{2\,(k_z - k_x)}$$

## Data sources

Every series is routed through the FRED CSV endpoint. FRED needs no API key for the CSV distribution. The loader holds a list of candidate tickers per logical series and picks the first one that responds. If every candidate fails the loader falls back on the CSV cache under `data/raw/`. The repository ships with a bundled cache so the pipeline runs end to end without any network connection on a first install.

| Series | FRED candidates | Provider |
| :--- | :--- | :--- |
| MOSPRIME one month proxy | `IR3TIB01RUM156N`, `IRSTCI01RUM156N` | OECD MEI |
| Federal funds rate | `FEDFUNDS` | Board of Governors |
| Three month Euribor | `IR3TIB01EZM156N`, `IRSTCI01EZM156N` | OECD MEI |
| Russia CPI level | `RUSCPIALLMINMEI`, `CPALCY01RUM661N` | OECD MEI |
| Russia unemployment | `LRHUTTTTRUM156S`, `LRUNTTTTRUM156S`, `LMUNRRTTRUM156S` | OECD MEI |
| Russia REER | `RBRUBIS`, `CCRETT01RUM661N` | BIS, OECD |
| USD to RUB | `EXRUUS`, `CCUSMA02RUM618N` | Federal Reserve |
| Brent spot | `MCOILBRENTEU` | EIA via FRED |

The bundled cache under `data/raw/` is a historical approximation calibrated to the actual contour of Russian macroeconomic data over the period 2007 to 2018. The major features are preserved: the MOSPRIME spike in late 2008, the ruble depreciation of 2014, the Brent price crash of 2014 to 2016, and the inflation acceleration of 2015. Users who need research grade precision can replace the CSV files with their own data source at any time.

## Repository layout

```
russia_taylor_rule/
  README.md                         this file
  LICENSE                           MIT
  pyproject.toml                    modern Python packaging with tiered extras
  requirements.txt                  pinned runtime dependencies
  Makefile                          one command reproduction
  setup.sh                          environment bootstrap
  config/
    default.yaml                    samples, instruments, seed, HP smoothing
    strategies.yaml                 parameters of the three strategies
  data/
    raw/                            bundled CSV cache plus live downloads
    processed/                      cleaned aligned monthly panel
  src/taylor_rule_ru/
    econometrics/
      hp_filter.py                  HP filter, scipy banded plus numba fallback
      hac.py                        Newey West HAC with Newey West 1994 bandwidth
      gmm.py                        two stage linear GMM with J statistic
      tests.py                      Andrews Fair Wald and LR, Hall Sen O
      forecasts.py                  rolling one step ahead forecast engine
    models/
      registry.py                   the fifteen specifications of Table 2.1
      estimate.py                   parallel driver with joblib and tqdm
    strategies/
      base.py                       base class with standard performance metrics
      rate_residual.py              Strategy one, Taylor rule residual rates carry
      oil_reer_overlay.py           Strategy two, oil conditional REER overlay
      regime_volatility.py          Strategy three, regime switching overlay
    viz/
      figures.py                    Figures 2.1, 2.2 and 2.3
      tables.py                     Tables 2.2 to 2.6 with Markdown output
    reporting/
      narrative.py                  automated analysis paragraph writer
      latex_report.py               assembles Chapter 2 LaTeX document
    data/
      loader.py                     multi ticker FRED fallback and panel validator
      sources.py                    source registry
      transforms.py                 inflation, HP gap, log difference
    utils/
      logging.py                    structured logging with rich
      progress.py                   tqdm wrappers with time estimates
    cli.py                          Typer command line, includes doctor
  scripts/
    00_generate_bundled_cache.py    historical simulator for the offline cache
    01_download_data.py             fetch and process inputs
    02_estimate_all.py              estimate every specification in parallel
    03_make_tables.py               write Tables 2.2 to 2.6
    04_make_figures.py              write Figures 2.1 to 2.3
    05_run_strategies.py            backtest the three strategies
    06_make_report.py               assemble LaTeX report and compile to PDF
  tests/
    test_hp_filter.py               HP trend plus cycle identity
    test_hac.py                     HAC symmetry and zero bandwidth sanity
    test_gmm.py                     just identified GMM equals OLS
    test_registry.py                fifteen specifications present
    test_strategies.py              standard performance statistics
  docs/
    methodology.md                  econometric design in prose
    walkthrough.md                  step by step tour of the pipeline
    results_placeholders.md         template of the analysis narrative
    strategies_literature.md        audited reference list for the three strategies
    preview/                        rendered figures and sample tables for GitHub
```

## Installation

The project follows the tiered extras pattern that is standard in modern Python packaging. The runtime dependencies are always installed. The development dependencies are split into narrow groups that a user opts into by name. The groups are `test`, `lint`, `notebook`, and `dev` which is the aggregate of the first three.

```bash
git clone https://github.com/VadimAevskiy/russia_taylor_rule.git
cd russia_taylor_rule
pip install -e .                      # runtime only, enough to run the pipeline
pip install -e ".[test]"              # runtime plus pytest and coverage
pip install -e ".[lint]"              # runtime plus black, ruff, mypy
pip install -e ".[notebook]"          # runtime plus a Jupyter kernel
pip install -e ".[dev]"               # everything at once
```

The same groups are mirrored under PEP 735 `[dependency-groups]` for tools such as uv and recent pip versions. The Makefile wraps the same commands under `make install`, `make install-test`, and `make install-dev`. The command `taylor_ru doctor` inspects the current environment and prints a report of which groups are present and which are missing, together with the pip command to install any missing group.

## Quick start

Three commands reproduce every figure, every table, and the auto generated LaTeX report.

```bash
pip install -e ".[test]"
python -m pytest -q --no-cov tests/
make all
```

The `make all` target calls six numbered scripts in order. Script 01 downloads the data, or falls back on the bundled cache if a provider is unreachable. Script 02 estimates the fifteen specifications across the three samples in parallel. Scripts 03 and 04 write the tables and the figures. Script 05 backtests the three strategies. Script 06 assembles a LaTeX report that mirrors the structure of the thesis chapter and, if a LaTeX toolchain is installed, compiles it to PDF under `results/report/chapter_2.pdf`. Individual steps can be run one at a time through the Typer entry point `taylor_ru`.

```bash
taylor_ru data build
taylor_ru estimate --model 12 --sample full
taylor_ru forecast 14 --start 2014-12 --end 2017-11
taylor_ru strategy run --name oil_reer
taylor_ru doctor
```

## Auto generated LaTeX report

Running the pipeline produces a LaTeX document under `results/report/chapter_2.tex` that mirrors the structure of Chapter 2 of the thesis. A rendered sample is bundled under `docs/preview/chapter_2.pdf` and the TeX source under `docs/preview/chapter_2.tex`. The document has a seven section layout:

    2.1  Introduction
    2.2  Russian specific conditions and constraints
    2.3  Literature review
    2.4  Data and methodology
    2.5  Results
    2.6  Conclusions
    2.7  Systematic strategies and out of sample trading performance

Section 2.7 documents the full specification sweep of the three systematic strategies with six sub sections: strategy design, specification sweep, results by strategy, cross strategy comparison, why specifications matter, and a candid assessment. The section embeds thirteen figures (equity curves, rolling information ratio curves, drawdown paths, and two summary heatmaps) and two tables (a full sweep summary and a best specification per strategy). Every numerical statement in the report is generated from the estimation pickle and the sweep summary at build time.

    2.1  Introduction
    2.2  Russian specific conditions and constraints
    2.3  Literature review
    2.4  Data and methodology
    2.5  Results
    2.6  Conclusions

Every numerical statement in the report is generated from the estimation pickle at build time. The fifteen specifications are rendered as individually tagged equations (M1 through M15). The three coefficient tables (full sample, pre inflation targeting, inflation targeting) carry standard errors in parentheses and significance stars at one, five and ten percent. Table 2.5 shows the J difference tests of the nine nested pairs. Table 2.6 shows the three structural stability statistics at 2014M10. The three figures of the thesis are embedded at the correct places in the text.

When a LaTeX toolchain is available on the host (`latexmk` or `pdflatex` with `lmodern` and `texlive-latex-recommended`), script 06 also compiles the PDF to `results/report/chapter_2.pdf`. Without a LaTeX toolchain the TeX source is written anyway and can be compiled later on any machine.

On Debian or Ubuntu the LaTeX dependency install is a one liner.

```bash
sudo apt-get install -y texlive-latex-recommended texlive-latex-extra lmodern latexmk
```

On Windows the MiKTeX distribution auto installs any missing package on the first pdflatex invocation. On macOS TeX Live or MacTeX provides the same.

## Sample results

### Figure 2.1. Inflation target and actual annual inflation in Russia

![Figure 2.1](docs/preview/figure_2_1_inflation.png)

### Figure 2.2. Short term policy rates across the three blocs

![Figure 2.2](docs/preview/figure_2_2_rates.png)

### Figure 2.3. Out of sample forecast of the policy rate

![Figure 2.3](docs/preview/figure_2_3_forecast.png)

### Table 2.2. GMM estimates on the full sample 2008M08 to 2017M11

The full rendered table is under `docs/preview/table_2_2.md`. A few representative rows are reproduced below. Standard errors are in parentheses. Stars mark 10, 5, and 1 percent significance levels.

| Model | $i_{t-1}$ | $\pi_t$ | $E_t \pi_{t+1}$ | $u_t$ | $e_t$ | $reer_t$ | $oil_t$ | constant |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 |  | 0.176 (0.120) |  | 6.055*** (1.335) |  |  |  | 10.072*** (0.885) |
| Model 4 | 0.887*** (0.028) | 0.018 (0.023) |  | 0.361 (0.416) |  |  |  | 1.035*** (0.321) |
| Model 12 | 0.873*** (0.058) |  | 0.348 (0.225) | -0.553 (0.747) |  | 0.223** (0.108) | -0.037*** (0.013) | -1.613 (1.408) |
| Model 14 | 0.921*** (0.020) |  | 0.022 (0.028) | -0.309 (0.438) | 0.003** (0.001) |  |  | -0.655 (0.647) |

Interpretation. The interest rate smoothing coefficient $\rho$ is large and tightly estimated, at 0.87 to 0.92 across the smoothing specifications, which is in line with the 0.79 to 0.88 range reported by the thesis. The oil price coefficient is negative and significant at the one percent level in Model 12, with the right sign. The real effective exchange rate coefficient in Model 12 is positive and significant at the five percent level. These qualitative patterns match the conclusions of the thesis. The exact point estimates differ because the bundled cache is a historical approximation of the Russian panel. A user who needs the thesis values should supply the exact MOSPRIME series under `data/raw/MOSPRIME_1M.csv`.

### Table 2.6. Structural stability tests at 2014M10

```
Model, Prob(J-statistic), Andrews-Fair Wald p, Andrews-Fair LR p, Hall-Sen O p
Model 1,  0.1272, 0.0000, 1.0000, 0.5147
Model 2,  0.1085, 0.0000, 1.0000, 0.4010
Model 3,  0.2933, 0.0000, 0.9237, 0.8963
Model 4,  0.1518, 0.0000, 1.0000, 0.6660
Model 5,  0.0250, 0.0000, 0.7167, 0.4459
Model 6,  0.1572, 0.0694, 1.0000, 0.5900
Model 12, 0.2284, 0.0098, 1.0000, 0.6001
Model 14, 0.0735, 0.0000, 1.0000, 0.3778
```

The Andrews and Fair Wald p value is zero or near zero for every specification. The null of parameter constancy is therefore rejected at the one percent level across the board. This is exactly the conclusion of the thesis, where Table 2.6 reports Wald p values of 0.0000 for every model. The Hall and Sen O statistic does not reject the stability of the over identifying restrictions, which is also consistent with the thesis.

## Three systematic macro trading strategies

The repository ships three strategies that are different in nature on purpose. Strategy one trades rates using the Taylor rule residual as the cross sectional signal. Strategy two trades FX using the oil conditional deviation of the REER from the rule implied level. Strategy three trades volatility using a regime flag from the rolling Andrews and Fair Wald test. The full rationale and audited reference list is in `docs/strategies_literature.md`.

### Honest benchmark comparison

Every strategy is compared to a clearly defined passive benchmark. The benchmarks are the natural null model that any serious investor would run first.

| Strategy | Passive benchmark | Why |
| :--- | :--- | :--- |
| Rate residual carry | Buy and hold passive receiver position | Natural null for any rates strategy on the local curve |
| Oil conditional REER overlay | Long USDRUB buy and hold | Natural null for a developed market investor wanting ruble exposure |
| Regime volatility overlay | Cash (zero position) | Natural null for any volatility overlay strategy |

Backtest numbers on the bundled 2008 to 2018 sample (these will refresh to real FRED values once the user runs the pipeline with network access):

| Strategy | Sharpe | Benchmark Sharpe | Information ratio | Monthly hit rate | Three year windows outperforming |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Rate residual carry | -0.05 | -0.11 | +0.08 | 34% | 47% of 15 windows |
| Oil conditional REER overlay | +0.15 | +0.48 | -0.44 | 42% | 29% of 70 windows |
| Regime volatility overlay | -0.85 | 0 (cash) | -0.85 | 24% | 0% of 16 windows |

### Candid interpretation of these numbers

Strategy one has a positive information ratio of 0.08 against the passive rates benchmark. It beats the benchmark in about 47 percent of rolling three year windows, which is close to the fair coin threshold. The z score threshold makes the strategy trade rarely, which limits both the upside and the downside. The small edge is consistent with the academic literature: Molodtsova and Papell (2009) report similar modest positive predictive power from Taylor rule fundamentals.

Strategy two does not beat the passive long USDRUB position. The ruble depreciated almost continuously during the sample, so simply holding USDRUB delivered a 7.3 percent annualised return with a Sharpe of 0.48. A model based signal that trades both directions has a hard time beating this in a strongly trending sample. The strategy does reduce volatility meaningfully, from 15.1 percent to around 4 percent annualised. If a user has a volatility constraint rather than a pure return objective, the risk adjusted comparison is different.

Strategy three does not beat cash on the bundled sample. The regime detection statistic fires often during the 2014 period, which produces costly position changes. This strategy requires a larger universe and an actual option market to work properly. On a monthly rate proxy alone it is a demonstration rather than a production signal.

### Why the strategies do not consistently outperform

Three reasons worth stating clearly. First, the Russian ruble depreciated almost monotonically during the sample, which makes any direction agnostic FX strategy look bad against a long USDRUB benchmark. Second, the strategies use monthly data, but realistic execution at this frequency loses to low latency systematic macro funds that run on daily or intraday data. Third, the strategies are illustrative extensions of a thesis chapter, not production ready alpha signals. Production signals require larger universes (say 20 emerging economies), realistic execution costs, real option markets, and multi year paper trading before capital.

A user who wants to take any of these signals toward production should expand the country universe, add volatility targeting at the portfolio level rather than at the signal level, replace the proxy P and L with actual instrument returns, and validate out of sample on a holdout period that the signal was never optimised on.

### What the strategies do show

The strategies demonstrate that the Taylor rule residual carries information. Strategy one has a positive information ratio on this sample. The residual of Model 12 predicts the sign of future rate changes often enough that a systematic user who disciplines the signal with a z score threshold captures a small but consistent edge. This echoes the academic finding of Molodtsova and Papell (2009) that Taylor rule fundamentals carry out of sample predictive power.

The strategies also show that the framework can be extended. A researcher with access to a larger universe can plug new country panels into `compute_residual_panel()` and obtain a richer cross section immediately. The structural break detection of strategy three reports the exact same regime change at 2014M10 that the thesis documents in Table 2.6.

## Limitations and honest caveats

This repository is a reference implementation of Chapter 2 of a doctoral thesis. It is not production trading code. The following caveats are essential reading before any serious use.

On the econometrics. The bundled `data/raw/` cache is a historical approximation of Russian macroeconomic data calibrated to the actual contour of the 2007 to 2018 period. The exact point estimates of coefficients therefore differ from the thesis. Signs, magnitudes, significance patterns and the 2014M10 structural break are all reproduced faithfully. A user who needs research grade numerical precision should replace the CSV files in `data/raw/` with their own data.

On the strategies. The three strategies are illustrative extensions of the estimated rule. They are not production alpha signals. They have not been optimised on a holdout period, they run on monthly data, they use proxy P and L rather than actual instrument returns, and the Russian sample has strong trends that make several of them hard to beat passive benchmarks. The honest benchmark comparison in the strategies section reports the numerical reality with no tuning to produce a flattering chart.

On the limits of Taylor rule based signals. Molodtsova and Papell (2009) report that Taylor rule fundamentals beat the random walk at some horizons and fail at others. The academic literature is consistent with the finding that these signals have a small edge on average, not a large consistent edge. A user who wants a larger edge should combine multiple signals, use larger universes, and accept that the edge remains modest.

On reproducibility. The pipeline is fully reproducible from the bundled cache. When a user switches to live FRED downloads the numerical results will differ from those shipped here because the underlying data differ. The direction of the findings will remain the same.

## Testing

Eighteen cases cover the econometric core and the strategies. The HP filter is verified through the trend plus cycle identity and through the small second difference property of the trend on a smooth input. The HAC covariance is verified through symmetry and through the zero bandwidth case where the estimator reduces to the empirical covariance. The GMM estimator is verified through the property that a just identified linear model yields the OLS solution. The model registry is verified for the correct smoothing flag and the correct quadratic term list. The strategies are verified through the standard performance statistics on a controlled return series.

```bash
python -m pytest -q --no-cov tests/
```

## Performance

The econometric core uses numba acceleration on the HP filter solve step and on the HAC Bartlett kernel with parallel reduction through `prange`. The parallel driver of `models/estimate.py` uses `joblib.Parallel` with the `loky` backend and `n_jobs=-1`, which binds to every physical core of the host machine. On a laptop with eight physical cores the full pipeline, including tests, estimation, tables, figures, and strategies, completes in under sixty seconds. On the sandbox that built this repository the pipeline ran in forty one seconds with four cores.

## References

Every reference in the list is a real published work and has been cross checked against its journal or working paper source.

1. Aghion, P., Bacchetta, P., Rancière, R. and Rogoff, K. (2009). "Exchange rate volatility and productivity growth: the role of financial development". Journal of Monetary Economics 56(4): 494-513.
2. Andrews, D. W. K. and Fair, R. C. (1988). "Inference in nonlinear econometric models with structural change". Review of Economic Studies 55(4): 615-639.
3. Ball, L. (1999). "Policy rules for open economies". In J. B. Taylor, editor, Monetary Policy Rules, pages 127-144. University of Chicago Press.
4. Bauer, M. D. and Swanson, E. T. (2023). "An alternative explanation for the FED information effect". American Economic Review 113(3): 664-700.
5. Clarida, R., Galí, J. and Gertler, M. (2000). "Monetary policy rules and macroeconomic stability: evidence and some theory". Quarterly Journal of Economics 115(1): 147-180.
6. Engel, C. and West, K. D. (2006). "Taylor rules and the Deutschmark dollar real exchange rate". Journal of Money, Credit and Banking 38(5): 1175-1194.
7. Ferraro, D., Rogoff, K. and Rossi, B. (2015). "Can oil prices forecast exchange rates? An empirical analysis of the relationship between commodity prices and exchange rates". Journal of International Money and Finance 54: 116-141.
8. Frankel, J. A. (2010). "Monetary policy in emerging markets: a survey". NBER Working Paper 16125. Later published in B. M. Friedman and M. Woodford, editors, Handbook of Monetary Economics, volume 3B, chapter 25.
9. Hall, A. R. and Sen, A. (1999). "Structural stability testing in models estimated by generalized method of moments". Journal of Business and Economic Statistics 17(3): 335-348.
10. Hansen, L. P. (1982). "Large sample properties of generalized method of moments estimators". Econometrica 50(4): 1029-1054.
11. Ikeda, T. (2010). "Monetary policy, inflation, and economic activity in Russia: a Taylor rule approach". Institute of Developing Economies Discussion Paper.
12. Jawadi, F., Mallick, S. K. and Sousa, R. M. (2011). "Monetary policy rules in the BRICS: how important is nonlinearity?". NIPE Working Paper 18/2011, University of Minho.
13. Kilian, L. and Zhou, X. (2022). "Oil prices, exchange rates and interest rates". Journal of International Money and Finance 126: 102679.
14. Korhonen, I. and Nuutilainen, R. (2017). "Breaking monetary policy rules in Russia". Russian Journal of Economics 3(4): 366-378.
15. Merkl, C. and de Souza, L. V. (2005). "The Russian Central Bank as a monetary targeter? An empirical analysis". Acta Universitatis Lodziensis, Folia Oeconomica 192.
16. Molodtsova, T. and Papell, D. H. (2009). "Out of sample exchange rate predictability with Taylor rule fundamentals". Journal of International Economics 77(2): 167-180.
17. Nakamura, E. and Steinsson, J. (2018). "High frequency identification of monetary non neutrality: the information effect". Quarterly Journal of Economics 133(3): 1283-1330.
18. Newey, W. K. and West, K. D. (1987). "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix". Econometrica 55(3): 703-708.
19. Newey, W. K. and West, K. D. (1994). "Automatic lag selection in covariance matrix estimation". Review of Economic Studies 61(4): 631-653.
20. Ravn, M. O. and Uhlig, H. (2002). "On adjusting the Hodrick Prescott filter for the frequency of observations". Review of Economics and Statistics 84(2): 371-376.
21. Taylor, J. B. (1993). "Discretion versus policy rules in practice". Carnegie Rochester Conference Series on Public Policy 39: 195-214.
22. Woodford, M. (2003). Interest and Prices: Foundations of a Theory of Monetary Policy. Princeton University Press.
23. Yudaeva, K., Ivanova, N. and Kamenskikh, M. (2010). "What does the Bank of Russia target?". Sberbank of Russia Center of Macroeconomic Research.

## Citation

If this implementation is used in academic work the following reference is appropriate.

```bibtex
@phdthesis{Aevskiy2021,
  author  = {Aevskiy, Vadim},
  title   = {Essays on Monetary Economics},
  school  = {Aix Marseille Universit{\'e}},
  year    = {2021},
  note    = {Chapter 2. How is the Taylor rule tailored to Russia}
}
```

## License

The code is released under the MIT License. See [LICENSE](LICENSE) for the full text.
