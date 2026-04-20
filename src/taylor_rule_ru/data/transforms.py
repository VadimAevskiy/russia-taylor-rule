"""Data transformations.

The transformations match those of Chapter 2 of the thesis. The module
exposes standalone functions and a convenience builder that produces the
cleaned panel directly consumable by the estimation module.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..econometrics.hp_filter import hp_filter


def year_over_year(series: pd.Series) -> pd.Series:
    """Return the year over year percent change of a level series.

    The output is expressed in percentage points. Missing values at the
    start of the series are preserved.
    """
    return 100.0 * (series / series.shift(12) - 1.0)


def log_difference(series: pd.Series, periods: int = 1) -> pd.Series:
    """Return the log difference over `periods` months expressed in percent."""
    return 100.0 * (np.log(series) - np.log(series.shift(periods)))


def hp_gap(series: pd.Series, lam: float = 129600.0) -> pd.Series:
    """Return the cyclical component of the Hodrick Prescott filter.

    The smoothing parameter default is 129 600 for monthly data as in
    Ravn and Uhlig (2002).
    """
    s = series.dropna()
    _, cycle = hp_filter(s.values.astype(np.float64), lam=lam)
    return pd.Series(cycle, index=s.index, name=f"{series.name}_HP_GAP")


def forward_realised_inflation(cpi_level: pd.Series, horizon_months: int = 1) -> pd.Series:
    """Return realised inflation over the next `horizon_months` months.

    The value at date t is the year over year inflation observed at
    date t plus `horizon_months`. This quantity proxies the expectation
    of future inflation in absence of a survey measure.
    """
    yoy = year_over_year(cpi_level)
    return yoy.shift(-horizon_months).rename(f"{cpi_level.name}_FWD_{horizon_months}M")


def build_clean_panel(panel: pd.DataFrame, hp_smoothing: float = 129600.0) -> pd.DataFrame:
    """Apply every transformation needed by the estimation module.

    Parameters
    ----------
    panel : DataFrame
        Raw monthly panel with the codes of the registry.
    hp_smoothing : float
        Smoothing parameter of the HP filter.

    Returns
    -------
    DataFrame
        Panel with the derived series appended. Every column is float.
    """
    out = panel.copy().astype(float)
    if "CPI_LEVEL" in out.columns:
        out["CPI_YOY"] = year_over_year(out["CPI_LEVEL"])
        # Fallback inflation expectations if the survey series is absent.
        if "CPI_YOY_EXP_1M" not in out.columns or out["CPI_YOY_EXP_1M"].isna().all():
            out["CPI_YOY_EXP_1M"] = forward_realised_inflation(out["CPI_LEVEL"], horizon_months=1)
    if "UNEMP" in out.columns:
        out["UNEMP_HP_GAP"] = hp_gap(out["UNEMP"], lam=hp_smoothing)
    if "REER" in out.columns:
        out["REER_LOG"] = np.log(out["REER"])
        # Gap expressed in percentage points, consistent with inflation.
        out["REER_GAP"] = 100.0 * hp_gap(out["REER_LOG"], lam=hp_smoothing)
    if "BRENT" in out.columns:
        out["BRENT_LOG"] = np.log(out["BRENT"])
        out["BRENT_GAP"] = 100.0 * hp_gap(out["BRENT_LOG"], lam=hp_smoothing)
    if "USDRUB" in out.columns:
        out["USDRUB_LOG"] = 100.0 * np.log(out["USDRUB"])
    return out
