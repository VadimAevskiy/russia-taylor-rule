"""Strategy comparison tables in CSV, Markdown and LaTeX.

Three tables are produced.

Table A. Summary across every (strategy, specification) pair. Columns are
the annualised mean, the annualised volatility, the Sharpe ratio, the
maximum drawdown, the hit ratio, the information ratio against the
passive benchmark, the monthly hit ratio of excess return, and the
proportion of rolling three year windows in which the strategy beats
the benchmark.

Table B. Best specification per strategy. For every strategy the table
reports the three specifications, ranked by information ratio. The table
is small and readable and suited to a publication abstract or to a blog
post.

Table C. Rolling window stability. For every (strategy, specification)
pair the table reports the mean rolling IR, its minimum, its maximum
and the proportion of windows with positive excess return.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..strategies.benchmarks import build_benchmark_returns
from ..strategies.rolling_analysis import (
    rolling_information_ratio,
    summarise_rolling_ir,
)
from ..strategies.specification_sweep import (
    BENCHMARK_KIND,
    load_sweep_returns,
    load_sweep_summary,
)

TAB_DIR = Path("results/tables")


def _format_float(x: float, digits: int = 3) -> str:
    if not np.isfinite(x):
        return ""
    return f"{x:.{digits}f}"


def _format_percent(x: float, digits: int = 0) -> str:
    if not np.isfinite(x):
        return ""
    return f"{100 * x:.{digits}f}%"


def build_table_a_all_specs() -> pd.DataFrame:
    """Wide summary table across every (strategy, specification) pair."""
    summary = load_sweep_summary()
    # Write as CSV and as Markdown for GitHub rendering.
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TAB_DIR / "table_strategies_all_specifications.csv", index=False)

    md_rows = ["| Strategy | Spec | Sharpe | IR | Monthly hit | 3y windows won |",
               "|---|---|---|---|---|---|"]
    for _, row in summary.iterrows():
        md_rows.append(
            f"| {row['strategy']} | M{int(row['model_id'])} "
            f"| {_format_float(row['sharpe_ratio'], 2)} "
            f"| {_format_float(row['information_ratio'], 2)} "
            f"| {_format_percent(row['monthly_hit_excess'])} "
            f"| {_format_percent(row['proportion_3y_windows_outperforming'])} |"
        )
    (TAB_DIR / "table_strategies_all_specifications.md").write_text("\n".join(md_rows), encoding="utf-8")
    return summary


def build_table_b_best_per_strategy() -> pd.DataFrame:
    """For every strategy return the specifications ranked by information ratio."""
    summary = load_sweep_summary()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    ranked = summary.sort_values(["strategy", "information_ratio"], ascending=[True, False])
    ranked.to_csv(TAB_DIR / "table_strategies_ranked_by_ir.csv", index=False)
    return ranked


def build_table_c_rolling_stability(panel: pd.DataFrame, window_months: int = 36) -> pd.DataFrame:
    """Rolling window stability summary for every (strategy, specification) pair."""
    summary = load_sweep_summary()
    rows = []
    for _, r in summary.iterrows():
        strategy_name = r["strategy"]
        model_id = int(r["model_id"])
        try:
            returns = load_sweep_returns(strategy_name, model_id)
        except FileNotFoundError:
            continue
        benchmark = build_benchmark_returns(panel, BENCHMARK_KIND[strategy_name])
        rolling_ir = rolling_information_ratio(returns, benchmark, window_months=window_months)
        s = summarise_rolling_ir(rolling_ir)
        rows.append({
            "strategy": strategy_name,
            "model_id": model_id,
            **s,
        })
    df = pd.DataFrame(rows)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / "table_strategies_rolling_stability.csv", index=False)
    return df


def build_all(panel: pd.DataFrame, window_months: int = 36) -> list[Path]:
    """Build the three strategy comparison tables."""
    a = build_table_a_all_specs()
    b = build_table_b_best_per_strategy()
    c = build_table_c_rolling_stability(panel, window_months)
    return [
        TAB_DIR / "table_strategies_all_specifications.csv",
        TAB_DIR / "table_strategies_all_specifications.md",
        TAB_DIR / "table_strategies_ranked_by_ir.csv",
        TAB_DIR / "table_strategies_rolling_stability.csv",
    ]
