"""Rolling window analysis of strategy performance.

The module computes two rolling statistics that are essential to judge
whether a strategy outperforms its benchmark in a stable way across
time rather than in one favorable window.

Rolling information ratio
-------------------------
For a strategy return series $r_t$ and a benchmark return series $b_t$
the excess return is $e_t = r_t - b_t$. The rolling information ratio
at time $t$ with window $H$ is the annualised mean of the excess return
over the window divided by the annualised volatility of the excess
return over the window. In formula,

$$IR_t^{(H)} = \\sqrt{12} \\cdot \\frac{\\overline{e}_{t-H+1:t}}{\\hat{\\sigma}_{t-H+1:t}(e)}$$

with monthly data and with $\\hat{\\sigma}$ the sample standard deviation
on the window.

Rolling Sharpe ratio
--------------------
Computed identically on the raw strategy returns.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


ANNUALISATION = 12.0


def rolling_information_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    window_months: int = 36,
) -> pd.Series:
    """Return a rolling annualised information ratio."""
    idx = strategy_returns.dropna().index.intersection(benchmark_returns.dropna().index)
    s = strategy_returns.loc[idx]
    b = benchmark_returns.loc[idx]
    excess = (s - b).rename("excess")
    mean = excess.rolling(window=window_months, min_periods=window_months).mean() * ANNUALISATION
    vol = excess.rolling(window=window_months, min_periods=window_months).std(ddof=1) * np.sqrt(ANNUALISATION)
    ir = mean / vol.replace(0.0, np.nan)
    return ir.rename("rolling_information_ratio")


def rolling_sharpe_ratio(
    returns: pd.Series,
    window_months: int = 36,
) -> pd.Series:
    """Return a rolling annualised Sharpe ratio."""
    r = returns.dropna()
    mean = r.rolling(window=window_months, min_periods=window_months).mean() * ANNUALISATION
    vol = r.rolling(window=window_months, min_periods=window_months).std(ddof=1) * np.sqrt(ANNUALISATION)
    return (mean / vol.replace(0.0, np.nan)).rename("rolling_sharpe")


def drawdown(returns: pd.Series) -> pd.Series:
    """Return the drawdown series of a return series."""
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    peak = equity.cummax()
    return (equity / peak - 1.0).rename("drawdown")


def summarise_rolling_ir(rolling_ir: pd.Series) -> dict:
    """Return a compact summary of the rolling information ratio path."""
    x = rolling_ir.dropna()
    if x.empty:
        return {
            "mean_rolling_ir": float("nan"),
            "min_rolling_ir": float("nan"),
            "max_rolling_ir": float("nan"),
            "proportion_positive": float("nan"),
            "n_windows": 0,
        }
    return {
        "mean_rolling_ir": float(x.mean()),
        "min_rolling_ir": float(x.min()),
        "max_rolling_ir": float(x.max()),
        "proportion_positive": float((x > 0).mean()),
        "n_windows": int(len(x)),
    }
