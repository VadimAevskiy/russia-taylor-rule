"""Benchmark comparison layer for the systematic strategies.

The module provides an honest assessment of whether a strategy
outperforms a passive benchmark. It does not claim consistent
outperformance. It measures it and reports the result truthfully.

The key metrics are the information ratio, the hit ratio of monthly
outperformance, and the proportion of rolling three year windows in
which the strategy beats the benchmark. The last metric is the closest
honest answer to the question `does this strategy consistently beat
its benchmark across time?`.

Notes on benchmark choice
-------------------------
For strategy one (rates carry) the natural benchmark is a buy and hold
proxy of a ruble denominated short rate instrument. The P and L is
approximated by the negative of the monthly change in the policy rate,
scaled to match the strategy leverage. This is the return of a passive
constant maturity receiver position.

For strategy two (oil conditional REER overlay) the benchmark is a
passive long USDRUB position. This captures the directional bias of a
developed market investor that wants ruble exposure without any model.

For strategy three (regime volatility overlay) the benchmark is a zero
position, that is cash. Volatility strategies are naturally measured
against cash because they have no underlying directional bias.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .base import performance_statistics


@dataclass
class BenchmarkComparison:
    """Container with strategy, benchmark and differential statistics."""

    strategy_statistics: Dict[str, float]
    benchmark_statistics: Dict[str, float]
    differential_statistics: Dict[str, float]
    rolling_window_months: int
    proportion_of_windows_outperforming: float
    number_of_windows: int


def _align(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> tuple:
    """Align two return series on their common monthly index."""
    common = strategy_returns.dropna().index.intersection(benchmark_returns.dropna().index)
    return strategy_returns.loc[common], benchmark_returns.loc[common]


def differential_statistics(
    strategy_returns: pd.Series, benchmark_returns: pd.Series
) -> Dict[str, float]:
    """Return statistics of the strategy minus benchmark return series."""
    s, b = _align(strategy_returns, benchmark_returns)
    diff = (s - b).rename("diff")
    stats = performance_statistics(diff)
    # Rename a few fields to their common differential names.
    info_ratio = stats.get("sharpe_ratio", float("nan"))
    return {
        "annualised_excess_mean": stats.get("annualised_mean", float("nan")),
        "annualised_excess_volatility": stats.get("annualised_volatility", float("nan")),
        "information_ratio": info_ratio,
        "hit_ratio_monthly_outperformance": float((diff > 0).mean()) if len(diff) else float("nan"),
        "n_months": int(len(diff)),
    }


def rolling_outperformance(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    window_months: int = 36,
) -> Dict[str, float]:
    """Return the proportion of rolling windows in which the strategy wins.

    The strategy is said to win a window if the cumulative strategy
    return over that window exceeds the cumulative benchmark return.
    """
    s, b = _align(strategy_returns, benchmark_returns)
    if len(s) < window_months + 1:
        return {"proportion_of_windows_outperforming": float("nan"), "number_of_windows": 0}
    strategy_cum = (1.0 + s.fillna(0.0)).rolling(window=window_months).apply(lambda x: np.prod(x) - 1.0, raw=True)
    benchmark_cum = (1.0 + b.fillna(0.0)).rolling(window=window_months).apply(lambda x: np.prod(x) - 1.0, raw=True)
    diff = (strategy_cum - benchmark_cum).dropna()
    if diff.empty:
        return {"proportion_of_windows_outperforming": float("nan"), "number_of_windows": 0}
    return {
        "proportion_of_windows_outperforming": float((diff > 0).mean()),
        "number_of_windows": int(len(diff)),
    }


def compare(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    rolling_window_months: int = 36,
) -> BenchmarkComparison:
    """Return a full benchmark comparison object."""
    s, b = _align(strategy_returns, benchmark_returns)
    strat_stats = performance_statistics(s)
    bench_stats = performance_statistics(b)
    diff_stats = differential_statistics(s, b)
    rolling_stats = rolling_outperformance(s, b, window_months=rolling_window_months)
    return BenchmarkComparison(
        strategy_statistics=strat_stats,
        benchmark_statistics=bench_stats,
        differential_statistics=diff_stats,
        rolling_window_months=rolling_window_months,
        proportion_of_windows_outperforming=rolling_stats["proportion_of_windows_outperforming"],
        number_of_windows=rolling_stats["number_of_windows"],
    )


def build_benchmark_returns(panel: pd.DataFrame, kind: str) -> pd.Series:
    """Return the passive benchmark return series for a given strategy.

    Parameters
    ----------
    panel : DataFrame
        Cleaned monthly panel.
    kind : str
        One of `rates_passive`, `fx_long_usdrub`, `cash`.

    Returns
    -------
    pd.Series
        Monthly returns of the passive benchmark. Scale is consistent
        with the strategy P and L proxy so the two series are directly
        comparable.
    """
    if kind == "rates_passive":
        # Passive receiver: negative of the monthly change in the rate
        # divided by one hundred so values are decimal returns.
        rate_change = panel["MOSPRIME_1M"].diff()
        return (-rate_change / 100.0).rename("benchmark_rates_passive")
    if kind == "fx_long_usdrub":
        return np.log(panel["USDRUB"]).diff().rename("benchmark_fx_long_usdrub")
    if kind == "cash":
        return pd.Series(0.0, index=panel.index, name="benchmark_cash")
    raise ValueError(f"Unknown benchmark kind {kind}")
