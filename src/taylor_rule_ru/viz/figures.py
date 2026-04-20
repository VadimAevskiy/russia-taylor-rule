"""Figures of Chapter 2.

The module produces three figures with a consistent publication style.
Every figure uses the same font family, the same axis grid, the same
palette, and the same layout. The styling follows the convention of
the Central Bank of Russia statistical bulletin.

Each function returns the path to the written PNG file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

FIG_DIR = Path("results/figures")

# Publication style palette. Navy, oxblood, slate grey, muted gold.
_PALETTE = {
    "navy": "#1f3a68",
    "oxblood": "#8c2f39",
    "slate": "#4b5358",
    "gold": "#b08a2e",
    "mist": "#a9b4c2",
}


def _set_style() -> None:
    """Apply a uniform matplotlib style for every figure."""
    plt.rcParams.update({
        "figure.figsize": (10, 5.5),
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.linewidth": 1.6,
    })


def _ensure_dir() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def _format_time_axis(ax: plt.Axes) -> None:
    """Apply yearly major locators and quarterly minor ticks."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))


def figure_2_1_inflation(panel: pd.DataFrame, target: float = 4.0, start: str = "2015-01") -> Path:
    """Figure 2.1. Inflation target and actual annual inflation in Russia."""
    _set_style()
    _ensure_dir()
    series = panel.loc[start:, "CPI_YOY"].dropna()
    fig, ax = plt.subplots()
    ax.plot(series.index, series.values, color=_PALETTE["navy"], label="Actual inflation")
    ax.axhline(target, color=_PALETTE["oxblood"], linestyle="--", linewidth=1.4,
               label=f"Inflation target {target:.0f} percent")
    ax.fill_between(series.index, target, series.values,
                    where=series.values >= target, color=_PALETTE["oxblood"], alpha=0.08)
    ax.fill_between(series.index, target, series.values,
                    where=series.values < target, color=_PALETTE["navy"], alpha=0.08)
    ax.set_title("Figure 2.1. Inflation target and actual annual inflation in Russia")
    ax.set_ylabel("Percent, year on year")
    ax.set_xlabel("")
    _format_time_axis(ax)
    ax.legend(loc="upper right")
    out_path = FIG_DIR / "figure_2_1_inflation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def figure_2_2_rates(panel: pd.DataFrame, start: str = "2007-01") -> Path:
    """Figure 2.2. Three month Euribor, federal funds rate, MOSPRIME one month rate."""
    _set_style()
    _ensure_dir()
    df = panel.loc[start:, ["EURIBOR_3M", "FEDFUNDS", "MOSPRIME_1M"]].dropna(how="all")
    fig, ax = plt.subplots()
    ax.plot(df.index, df["MOSPRIME_1M"], color=_PALETTE["navy"], label="MOSPRIME one month, Russia")
    ax.plot(df.index, df["FEDFUNDS"], color=_PALETTE["oxblood"], label="Federal funds rate, United States")
    ax.plot(df.index, df["EURIBOR_3M"], color=_PALETTE["gold"], label="Three month Euribor, Euro area")
    ax.set_title("Figure 2.2. Short term policy rates across the three blocs")
    ax.set_ylabel("Percent")
    ax.set_xlabel("")
    _format_time_axis(ax)
    ax.legend(loc="upper right")
    out_path = FIG_DIR / "figure_2_2_rates.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def figure_2_3_forecast(
    actual: pd.Series, forecasts: Dict[int, pd.Series], start: str = "2013-01"
) -> Path:
    """Figure 2.3. One step ahead forecast of the policy rate for three models."""
    _set_style()
    _ensure_dir()
    colour_for = {
        1: _PALETTE["oxblood"],
        13: _PALETTE["gold"],
        14: _PALETTE["slate"],
    }
    fig, ax = plt.subplots()
    ax.plot(
        actual.loc[start:].index,
        actual.loc[start:].values,
        color=_PALETTE["navy"],
        label="Actual MOSPRIME one month",
        linewidth=2.0,
    )
    for model_id, series in forecasts.items():
        colour = colour_for.get(int(model_id), _PALETTE["mist"])
        ax.plot(
            series.index,
            series.values,
            color=colour,
            linestyle="--",
            label=f"Forecast, Model {model_id}",
        )
    # Shade the out of sample horizon.
    horizon_start = min(s.index.min() for s in forecasts.values()) if forecasts else None
    if horizon_start is not None:
        ax.axvspan(horizon_start, actual.loc[start:].index.max(), color=_PALETTE["mist"], alpha=0.12)
    ax.set_title("Figure 2.3. Out of sample forecast of the policy rate")
    ax.set_ylabel("Percent")
    ax.set_xlabel("")
    _format_time_axis(ax)
    ax.legend(loc="upper right")
    out_path = FIG_DIR / "figure_2_3_forecast.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
