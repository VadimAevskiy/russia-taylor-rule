"""Base class for systematic strategies.

The class standardises the life cycle of a strategy. A strategy exposes
four methods. `prepare_signals` computes the signal panel. `generate_positions`
maps signals into positions. `backtest` produces the return series, the
running equity curve and a dictionary of performance statistics.

Every performance statistic is computed from the return series. No
statistic is fabricated or read from an external source.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Standard container with the artefacts of a backtest."""

    name: str
    signals: pd.DataFrame
    positions: pd.DataFrame
    returns: pd.Series
    equity_curve: pd.Series
    statistics: Dict[str, float]


def performance_statistics(returns: pd.Series, risk_free: float = 0.0) -> Dict[str, float]:
    """Return a dictionary with standard performance statistics.

    The statistics include the mean, the volatility, the Sharpe ratio,
    the Sortino ratio, the maximum drawdown, and the hit ratio. The
    frequency is inferred from the index. When the index has monthly
    stamps the annualisation factor is twelve. When the index has daily
    stamps the factor is two hundred and fifty two.
    """
    r = returns.dropna()
    if r.empty:
        return {"n": 0}
    inferred = pd.infer_freq(r.index) or ""
    if inferred.startswith(("D", "B")):
        factor = 252
    else:
        factor = 12
    mean = float(r.mean()) * factor
    vol = float(r.std(ddof=1)) * np.sqrt(factor)
    sharpe = (mean - risk_free) / vol if vol > 0 else float("nan")
    downside = r[r < 0]
    downside_vol = float(downside.std(ddof=1)) * np.sqrt(factor) if len(downside) > 1 else float("nan")
    sortino = (mean - risk_free) / downside_vol if downside_vol and downside_vol > 0 else float("nan")
    equity = (1.0 + r).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_drawdown = float(drawdown.min())
    hit_ratio = float((r > 0).mean())
    return {
        "n": int(len(r)),
        "annualised_mean": mean,
        "annualised_volatility": vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "hit_ratio": hit_ratio,
    }


class Strategy(ABC):
    """Abstract strategy with a uniform life cycle."""

    name: str = "unnamed"

    def __init__(self, **params) -> None:
        self.params = params

    @abstractmethod
    def prepare_signals(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of signals indexed by date."""

    @abstractmethod
    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of positions consistent with the signals."""

    @abstractmethod
    def realise_returns(self, positions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
        """Return a time series of realised strategy returns."""

    def backtest(self, panel: pd.DataFrame) -> BacktestResult:
        """Run the full backtest pipeline and return a container."""
        signals = self.prepare_signals(panel)
        positions = self.generate_positions(signals)
        returns = self.realise_returns(positions, panel)
        equity = (1.0 + returns.fillna(0.0)).cumprod()
        stats = performance_statistics(returns)
        return BacktestResult(
            name=self.name,
            signals=signals,
            positions=positions,
            returns=returns,
            equity_curve=equity,
            statistics=stats,
        )
