#!/usr/bin/env python
"""Script 05. Run the systematic strategies with a specification sweep.

Usage
-----
    python scripts/05_run_strategies.py

The script runs three systematic strategies across a curated grid of
Taylor rule specifications, computes the benchmark comparison, the
rolling window analysis, and writes every artefact under
`results/strategies/sweep/` and `results/figures/`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from taylor_rule_ru.config import load_config, load_strategy_config
from taylor_rule_ru.strategies.benchmarks import build_benchmark_returns, compare
from taylor_rule_ru.strategies.specification_sweep import (
    BENCHMARK_KIND,
    run_sweep,
)
from taylor_rule_ru.viz import strategy_figures, strategy_tables
from taylor_rule_ru.utils.logging import get_logger

logger = get_logger(__name__, log_file="results/logs/05_strategies.log")


def main() -> None:
    strategy_params = load_strategy_config()
    panel = pd.read_parquet("data/processed/panel.parquet")

    Path("results/strategies").mkdir(parents=True, exist_ok=True)
    Path("results/strategies/sweep").mkdir(parents=True, exist_ok=True)

    # Run the full specification sweep. Writes the per specification
    # artefacts under results/strategies/sweep/ and returns the summary.
    summary = run_sweep(panel, strategy_params, out_dir="results/strategies/sweep")
    summary.to_csv("results/strategies/summary.csv", index=False)
    logger.info("Sweep complete. %d rows across %d strategies",
                len(summary), summary["strategy"].nunique())

    # Tables.
    table_paths = strategy_tables.build_all(panel, window_months=36)
    for path in table_paths:
        logger.info("Wrote %s", path)

    # Figures.
    figure_paths = strategy_figures.build_all(panel, window_months=36)
    for path in figure_paths:
        logger.info("Wrote %s", path)

    # Log the final honest numbers per (strategy, spec).
    for _, row in summary.iterrows():
        logger.info(
            "%s M%02d vs %s  IR=%+.2f  monthly_hit=%3.0f%%  3y_won=%3.0f%%",
            row["strategy"], int(row["model_id"]), row["benchmark"],
            row["information_ratio"] if pd.notna(row["information_ratio"]) else 0.0,
            100 * row["monthly_hit_excess"] if pd.notna(row["monthly_hit_excess"]) else 0.0,
            100 * row["proportion_3y_windows_outperforming"]
            if pd.notna(row["proportion_3y_windows_outperforming"]) else 0.0,
        )


if __name__ == "__main__":
    main()
