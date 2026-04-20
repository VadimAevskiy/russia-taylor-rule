"""Sweep each systematic strategy across multiple Taylor rule specifications.

Rationale
---------
Each strategy in the project consumes one Taylor rule specification as
its engine. Strategy one uses Model 12 by default for the residual
signal. Strategy two uses Model 12 for the long run REER relationship.
Strategy three uses Model 14 to detect the regime. A natural question
for a publication report is how much the strategy performance depends
on the chosen specification. This module answers it by running each
strategy once per specification in a small grid and recording every
artefact.

Design
------
For each strategy the sweep iterates over a curated list of
specifications. The list for each strategy is chosen so that it spans
the main dimensions of variation relevant to that strategy.

Strategy one, rate residual carry. The residual depends on which
regressors enter the rule. The sweep covers models with and without
interest rate smoothing, with current inflation versus expected
inflation, and with versus without the oil price. M4, M5, M6 (current
inflation, smoothing, with and without oil and REER), M10, M11, M12
(expected inflation, smoothing), and M14 (expected inflation,
smoothing, with nominal exchange rate).

Strategy two, oil conditional REER overlay. The signal requires the
rule to contain both REER and the oil price. The sweep covers M6, M11
and M12, which are the three nested specifications with those two
regressors.

Strategy three, regime volatility overlay. The regime flag depends on
which rule is tested for structural stability. The sweep covers M11
(smoothing, expected inflation, REER), M12 (M11 plus oil), and M14
(smoothing, expected inflation, nominal exchange rate).

Output
------
For each (strategy, specification) pair the sweep stores the return
series, the equity curve and a row of statistics. The results are
written under `results/strategies/sweep/` and summarised in a single
wide DataFrame that the LaTeX reporter consumes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..config import Config, load_config
from .base import BacktestResult, performance_statistics
from .benchmarks import build_benchmark_returns, compare
from .oil_reer_overlay import OilREERCarry
from .rate_residual import TaylorRuleResidualCarry
from .regime_volatility import RegimeVolatilityOverlay
from ..utils.logging import get_logger

logger = get_logger(__name__)


# Curated specification grids per strategy. See the module docstring for
# the rationale behind each choice.
SPEC_GRID: Dict[str, List[int]] = {
    "rate_residual_carry": [4, 5, 6, 10, 11, 12, 14],
    "oil_reer_overlay": [6, 11, 12],
    "regime_volatility_overlay": [11, 12, 14],
}


# Natural passive benchmark per strategy.
BENCHMARK_KIND: Dict[str, str] = {
    "rate_residual_carry": "rates_passive",
    "oil_reer_overlay": "fx_long_usdrub",
    "regime_volatility_overlay": "cash",
}


@dataclass
class SweepEntry:
    """Container for one (strategy, specification) backtest."""

    strategy_name: str
    model_id: int
    returns: pd.Series
    equity_curve: pd.Series
    benchmark_returns: pd.Series
    summary: Dict[str, float]


def _instantiate(strategy_name: str, model_id: int, config: Config, params: dict) -> object:
    """Instantiate a strategy with an override of the model identifier.

    The mapping between a strategy and its constructor argument name is
    kept explicit here. Strategy one uses `model_id`. Strategy two and
    strategy three use `base_model`.
    """
    if strategy_name == "rate_residual_carry":
        return TaylorRuleResidualCarry(
            config=config,
            **{**params, "model_id": model_id},
        )
    if strategy_name == "oil_reer_overlay":
        return OilREERCarry(
            config=config,
            **{**params, "base_model": model_id},
        )
    if strategy_name == "regime_volatility_overlay":
        return RegimeVolatilityOverlay(
            config=config,
            **{**params, "base_model": model_id},
        )
    raise ValueError(f"Unknown strategy {strategy_name}")


def _summary_row(strategy_name: str, model_id: int, result: BacktestResult, panel: pd.DataFrame) -> Dict[str, float]:
    """Return the row of summary statistics for one sweep entry."""
    benchmark_kind = BENCHMARK_KIND[strategy_name]
    benchmark_returns = build_benchmark_returns(panel, benchmark_kind)
    comp = compare(result.returns, benchmark_returns, rolling_window_months=36)

    row: Dict[str, float] = {
        "strategy": strategy_name,
        "model_id": model_id,
        "benchmark": benchmark_kind,
        "n_months": int(result.statistics.get("n", 0)),
        "annualised_mean": result.statistics.get("annualised_mean", float("nan")),
        "annualised_volatility": result.statistics.get("annualised_volatility", float("nan")),
        "sharpe_ratio": result.statistics.get("sharpe_ratio", float("nan")),
        "sortino_ratio": result.statistics.get("sortino_ratio", float("nan")),
        "max_drawdown": result.statistics.get("max_drawdown", float("nan")),
        "hit_ratio": result.statistics.get("hit_ratio", float("nan")),
        "benchmark_sharpe": comp.benchmark_statistics.get("sharpe_ratio", float("nan")),
        "information_ratio": comp.differential_statistics.get("information_ratio", float("nan")),
        "monthly_hit_excess": comp.differential_statistics.get("hit_ratio_monthly_outperformance", float("nan")),
        "proportion_3y_windows_outperforming": comp.proportion_of_windows_outperforming,
        "n_3y_windows": comp.number_of_windows,
    }
    return row


def run_sweep(panel: pd.DataFrame, strategy_config: dict, out_dir: Path | str = "results/strategies/sweep") -> pd.DataFrame:
    """Run the full specification sweep and return the summary DataFrame.

    Parameters
    ----------
    panel : DataFrame
        Cleaned monthly macro panel.
    strategy_config : dict
        Dictionary from `config/strategies.yaml` with default parameters
        for every strategy.
    out_dir : path like
        Directory under which the per specification artefacts are saved.

    Returns
    -------
    pd.DataFrame
        One row per (strategy, specification) pair with the full set of
        performance and benchmark statistics.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config()

    all_rows: List[Dict[str, float]] = []
    for strategy_name, model_ids in SPEC_GRID.items():
        default_params = dict(strategy_config.get(
            strategy_name.replace("_overlay", "").replace("_carry", "").replace("rate_residual", "rate_residual"), {}
        ))
        # Map the YAML key for every strategy explicitly.
        yaml_key = {
            "rate_residual_carry": "rate_residual",
            "oil_reer_overlay": "oil_reer_overlay",
            "regime_volatility_overlay": "regime_volatility",
        }[strategy_name]
        default_params = dict(strategy_config.get(yaml_key, {}))
        # Strip the model id key that the sweep overrides explicitly so
        # the kwargs do not collide with the override.
        for drop_key in ("model_id", "base_model"):
            default_params.pop(drop_key, None)

        for model_id in model_ids:
            logger.info("Sweep %s on M%02d", strategy_name, model_id)
            try:
                strategy = _instantiate(strategy_name, model_id, config, default_params)
                result = strategy.backtest(panel)
            except Exception as exc:
                logger.warning("Sweep %s on M%02d failed. %s", strategy_name, model_id, exc)
                continue

            tag = f"{strategy_name}_M{model_id:02d}"
            result.returns.to_csv(out / f"{tag}_returns.csv", header=True)
            result.equity_curve.to_csv(out / f"{tag}_equity.csv", header=True)
            row = _summary_row(strategy_name, model_id, result, panel)
            all_rows.append(row)

    summary = pd.DataFrame(all_rows)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def load_sweep_summary(path: Path | str = "results/strategies/sweep/summary.csv") -> pd.DataFrame:
    """Load the summary DataFrame written by `run_sweep`."""
    return pd.read_csv(path)


def load_sweep_returns(strategy_name: str, model_id: int, base_dir: Path | str = "results/strategies/sweep") -> pd.Series:
    """Load the monthly return series of a specific (strategy, spec) pair."""
    path = Path(base_dir) / f"{strategy_name}_M{model_id:02d}_returns.csv"
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    return df.iloc[:, 0]


def load_sweep_equity(strategy_name: str, model_id: int, base_dir: Path | str = "results/strategies/sweep") -> pd.Series:
    """Load the equity curve of a specific (strategy, spec) pair."""
    path = Path(base_dir) / f"{strategy_name}_M{model_id:02d}_equity.csv"
    df = pd.read_csv(path, parse_dates=[0], index_col=0)
    return df.iloc[:, 0]
