"""Command line entry point.

The command line exposes the main sub commands of the pipeline. The
Typer library gives a clean help screen and automatic completion.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import load_config
from .data.loader import build_panel
from .data.transforms import build_clean_panel
from .models.estimate import estimate_all, estimate_one
from .econometrics.forecasts import rolling_forecast
from .utils.logging import get_logger

app = typer.Typer(help="Taylor rule reference implementation for Russia")
data_app = typer.Typer(help="Data commands")
strategy_app = typer.Typer(help="Strategy commands")
app.add_typer(data_app, name="data")
app.add_typer(strategy_app, name="strategy")

logger = get_logger(__name__)


@data_app.command("build")
def data_build(
    start: str = typer.Option("2007-01", help="First month in YYYY-MM"),
    end: str = typer.Option("2018-12", help="Last month in YYYY-MM"),
    skip_fetch: bool = typer.Option(False, help="Only use cached data"),
) -> None:
    """Fetch raw series and write a processed panel under data/processed/."""
    import os
    if skip_fetch:
        os.environ["TAYLOR_RU_SKIP_FETCH"] = "1"
    panel = build_panel(start=start, end=end)
    cleaned = build_clean_panel(panel)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet("data/processed/panel.parquet")
    typer.echo(f"Wrote {cleaned.shape[0]} rows and {cleaned.shape[1]} columns to data/processed/panel.parquet")


@app.command("estimate")
def estimate(
    model: Optional[int] = typer.Option(None, help="Model identifier. None runs every model"),
    sample: Optional[str] = typer.Option(None, help="Sample name. None runs every sample"),
    n_jobs: int = typer.Option(-1, help="Number of joblib workers"),
) -> None:
    """Estimate one or every specification on one or every sample."""
    import pandas as pd

    config = load_config()
    panel = pd.read_parquet("data/processed/panel.parquet")
    if model is not None and sample is not None:
        key, result = estimate_one(panel, int(model), config, sample)
        typer.echo(f"Estimated Model {key[0]} on sample {key[1]}")
        typer.echo(f"Coefficients: {dict(zip(result.regressor_names, result.coefficients))}")
        typer.echo(f"J statistic = {result.j_statistic:.3f} with p value {result.j_p_value:.3f}")
        return
    model_ids = [int(model)] if model is not None else None
    sample_names = [sample] if sample is not None else None
    results = estimate_all(panel, config, model_ids=model_ids, sample_names=sample_names, n_jobs=n_jobs)
    typer.echo(f"Estimated {len(results)} model and sample combinations")


@app.command("forecast")
def forecast(
    model: int = typer.Argument(..., help="Model identifier"),
    start: str = typer.Option("2014-12", help="Start of the forecast horizon"),
    end: str = typer.Option("2017-11", help="End of the forecast horizon"),
    in_sample_end: str = typer.Option("2014-11", help="Last month of the in sample window"),
) -> None:
    """Run a rolling out of sample forecast for one specification."""
    import pandas as pd

    config = load_config()
    panel = pd.read_parquet("data/processed/panel.parquet")
    result = rolling_forecast(panel, model, config, in_sample_end, end)
    typer.echo(f"Model {model}: RMSE = {result.rmse:.3f}, MAE = {result.mae:.3f}")


@strategy_app.command("run")
def strategy_run(
    name: str = typer.Option("rate_residual", help="One of rate_residual, oil_reer, regime_volatility"),
) -> None:
    """Backtest one of the three systematic strategies."""
    import pandas as pd

    from .strategies.rate_residual import TaylorRuleResidualCarry
    from .strategies.oil_reer_overlay import OilREERCarry
    from .strategies.regime_volatility import RegimeVolatilityOverlay

    panel = pd.read_parquet("data/processed/panel.parquet")
    strategies = {
        "rate_residual": TaylorRuleResidualCarry(),
        "oil_reer": OilREERCarry(),
        "regime_volatility": RegimeVolatilityOverlay(),
    }
    if name not in strategies:
        typer.echo(f"Unknown strategy {name}. Choose one of {list(strategies.keys())}")
        raise typer.Exit(code=1)
    result = strategies[name].backtest(panel)
    typer.echo(f"Strategy {result.name} statistics")
    for key, value in result.statistics.items():
        typer.echo(f"  {key:<22} {value}")


@app.command("doctor")
def doctor() -> None:
    """Report which extras are installed and suggest install commands.

    The runtime extras are always required. The test, lint and notebook
    extras are optional. The command prints a green OK or a red MISSING
    marker for each group and prints the pip command to install the
    missing groups.
    """
    import importlib.util

    def has(module: str) -> bool:
        return importlib.util.find_spec(module) is not None

    groups = {
        "runtime": ("numpy", "pandas", "scipy", "numba", "statsmodels",
                    "joblib", "tqdm", "yaml", "requests", "matplotlib",
                    "seaborn", "rich", "typer", "pydantic", "pyarrow"),
        "test":    ("pytest", "pytest_cov", "xdist"),
        "lint":    ("black", "ruff", "mypy"),
        "notebook": ("ipykernel",),
    }
    aliases = {"yaml": "pyyaml", "xdist": "pytest-xdist", "pytest_cov": "pytest-cov"}

    typer.echo("Environment report for taylor_rule_ru")
    typer.echo("=" * 50)
    missing_groups: list[str] = []
    for group, modules in groups.items():
        missing = [aliases.get(m, m) for m in modules if not has(m)]
        if missing:
            typer.echo(f"  [MISSING] {group:<10} needs {', '.join(missing)}")
            if group != "runtime":
                missing_groups.append(group)
        else:
            typer.echo(f"  [OK]      {group}")
    typer.echo("=" * 50)
    if missing_groups:
        extras = ",".join(missing_groups)
        typer.echo(f"To install the missing optional groups run:")
        typer.echo(f"  pip install -e \".[{extras}]\"")
    else:
        typer.echo("All optional groups are available.")


if __name__ == "__main__":
    app()
