# Walkthrough

This document guides a new reader through the full pipeline. It describes every script, every module, and every transformation in the order in which they are executed. The goal is that a user with a working Python environment can follow along and understand exactly what each step does.

## Step 0. Clone and install

```bash
git clone https://github.com/VadimAevskiy/russia_taylor_rule.git
cd russia_taylor_rule
pip install -e ".[test]"
```

The install pulls the runtime stack (numpy, pandas, scipy, statsmodels, numba, joblib, tqdm, matplotlib, seaborn, rich, typer, pydantic, pyarrow, requests, pyyaml) plus pytest. The stack is pinned only with lower bounds in `pyproject.toml` so wheels for Python 3.11, 3.12, 3.13 and 3.14 all work out of the box.

## Step 1. Data ingestion

Script `scripts/01_download_data.py` calls `build_panel()` from `taylor_rule_ru.data.loader`. The loader iterates over the registry in `taylor_rule_ru.data.sources`. Each series has a list of candidate FRED tickers. The fetcher tries each candidate and returns the first one that responds with a non empty CSV.

When every ticker fails the loader falls back on the bundled cache under `data/raw/`. The repository ships with a full cache covering 2007 to 2018 so the pipeline works offline on a first run.

Once every series is in memory the loader calls `build_clean_panel()` from `taylor_rule_ru.data.transforms` which applies the following transformations.

1. Year on year inflation rate $\pi_t$ from the CPI level series.
2. One month ahead forward realised inflation as a proxy for inflation expectations.
3. Unemployment gap as the cyclical component of the HP filter with smoothing parameter 129 600.
4. Log of the real effective exchange rate and its HP gap, multiplied by one hundred to express in percent.
5. Log of the Brent price and its HP gap.
6. Log of the USD to RUB rate multiplied by one hundred.

The cleaned panel is written to `data/processed/panel.parquet`. The panel validator then checks that every column listed in `REQUIRED_COLUMNS` is present and that at least twenty four complete observations are available. Failure raises a clear error before any estimation.

## Step 2. Model estimation

Script `scripts/02_estimate_all.py` calls `estimate_all()` from `taylor_rule_ru.models.estimate`. The driver loops over the fifteen specifications registered in `taylor_rule_ru.models.registry` and over the three samples defined in `config/default.yaml`, which gives forty five model and sample combinations.

For each combination `build_inputs()` assembles the regressor matrix $x$, the instrument matrix $z$, and the dependent vector $i$, drops observations with missing values, and hands them to `estimate_gmm()` from `taylor_rule_ru.econometrics.gmm`.

The GMM estimator is linear, so a closed form is available for the first order condition. The first stage uses the identity weighting matrix. The HAC covariance of the first stage residuals is computed with the Newey West Bartlett kernel, and its inverse becomes the efficient weighting matrix. The second stage then updates the estimate. Standard errors come from the sandwich formula with the bandwidth automatically chosen by the Newey and West (1994) rule, capped to protect against near singular HAC matrices on short samples.

All estimation runs in parallel through `joblib.Parallel` with `backend="loky"` and `n_jobs=-1`. A tqdm progress bar reports the remaining time. The forty five estimations complete in about thirteen seconds on the sandbox, under ten seconds on a typical modern laptop.

The dictionary of GMM results is pickled to `results/estimates.pkl`.

## Step 3. Tables

Script `scripts/03_make_tables.py` reads the pickle and writes five tables.

| File | Content |
| :--- | :--- |
| `table_2_2.csv`, `.md` | GMM estimates for the full sample 2008M08 to 2017M11 |
| `table_2_3.csv`, `.md` | GMM estimates for the pre inflation targeting sample ending 2014M11 |
| `table_2_4.csv`, `.md` | GMM estimates for the inflation targeting sample starting 2014M12 |
| `table_2_5.csv` | Nested J difference tests for the nine nested pairs of specifications |
| `table_2_6.csv` | Structural stability statistics at 2014M10 |

Every CSV is paired with a human readable Markdown version. Point estimates are followed by standard errors in parentheses and by significance stars at the ten, five, and one percent levels.

## Step 4. Figures

Script `scripts/04_make_figures.py` renders three figures with a consistent publication style. The palette is navy, oxblood, slate grey, and muted gold. The font family is a classic serif. The grid is light and dashed. Every figure has proper axis labels, a title in bold, and a legend without a frame.

1. **Figure 2.1** shows the actual annual inflation rate against the CBR target of four percent, from January 2015 onward.
2. **Figure 2.2** shows the MOSPRIME one month rate, the federal funds rate, and the three month Euribor on a single axis from January 2007.
3. **Figure 2.3** shows the one step ahead out of sample forecast of the policy rate for Models 1, 13, and 14, together with the actual MOSPRIME, with the out of sample window shaded.

The rolling forecast is produced by `rolling_forecast()` from `taylor_rule_ru.econometrics.forecasts`. The estimation window starts at the first date of the full sample and extends by one observation at every step of the horizon. This emulates a real time exercise without look ahead bias.

## Step 5. Strategies

Script `scripts/05_run_strategies.py` backtests the three systematic strategies. Each strategy follows the same life cycle: `prepare_signals()` computes the signal panel, `generate_positions()` maps the signal into positions, `realise_returns()` returns the monthly P and L. The base class in `taylor_rule_ru.strategies.base` then wraps the output with standard performance statistics: annualised mean, annualised volatility, Sharpe ratio, Sortino ratio, maximum drawdown, hit ratio.

The three strategies, the academic literature behind each one, and the key parameters are documented in `docs/strategies_literature.md` and in `config/strategies.yaml`.

## Step 6. Reading the output

After `make all` finishes the repository has the following fresh artefacts.

```
results/
  tables/
    table_2_2.csv, table_2_2.md
    table_2_3.csv, table_2_3.md
    table_2_4.csv, table_2_4.md
    table_2_5.csv
    table_2_6.csv
  figures/
    figure_2_1_inflation.png
    figure_2_2_rates.png
    figure_2_3_forecast.png
  strategies/
    summary.csv
    rate_residual_carry_returns.csv, rate_residual_carry_equity.csv
    oil_reer_overlay_returns.csv, oil_reer_overlay_equity.csv
    regime_volatility_overlay_returns.csv, regime_volatility_overlay_equity.csv
  estimates.pkl
  logs/01_download.log, 02_estimate.log, 03_tables.log, 04_figures.log, 05_strategies.log
```

Every artefact is a plain text file or a PNG image. Nothing is locked in a binary format. The intent is that a researcher who wants to reproduce or extend the analysis can open any file in any editor.

## Diagnosing problems

The command line entry point has a diagnostic mode.

```bash
taylor_ru doctor
```

The doctor inspects the Python environment and prints an `[OK]` or `[MISSING]` flag for each optional group (runtime, test, lint, notebook). If any group is missing the doctor prints the pip command that installs it. Combined with the logs under `results/logs/` this makes most problems easy to locate.

## Extending the analysis

Three natural extensions are prepared in the code.

1. Add a new specification. Edit `src/taylor_rule_ru/models/registry.py` and append an entry to the `SPECIFICATIONS` dictionary. The estimation loop picks it up automatically.
2. Add a new data source. Add an entry to `src/taylor_rule_ru/data/sources.py` and, if needed, a fetcher in `src/taylor_rule_ru/data/loader.py`. The transforms layer in `src/taylor_rule_ru/data/transforms.py` already accepts arbitrary columns.
3. Add a new strategy. Subclass `Strategy` in `src/taylor_rule_ru/strategies/base.py` and implement the three abstract methods. Add an entry to `scripts/05_run_strategies.py` and to `config/strategies.yaml`.

Each of these extensions is covered by the existing test suite, so a new contribution is immediately verified by `python -m pytest -q`.
