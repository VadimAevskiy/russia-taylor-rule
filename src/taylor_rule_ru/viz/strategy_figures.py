"""Publication style figures for the systematic strategies.

Design principles
-----------------
1.  Each figure is tightly scaled to the range of data actually
    present. Left half of the x axis is never empty. When a strategy
    signal only starts after a warm up period, the x axis begins at the
    first signal month.
2.  Every strategy plot contains the matching passive benchmark on the
    same axis. The benchmark is drawn with a clearly different style
    (dashed black line) so the visual comparison is immediate.
3.  Panel layouts rather than single plots when a figure has more than
    three series. A dashboard layout shows each specification against
    the benchmark in its own subplot with a shared y axis.
4.  Every figure carries a subtitle that states the benchmark and the
    sample window.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..strategies.rolling_analysis import (
    drawdown,
    rolling_information_ratio,
)
from ..strategies.specification_sweep import (
    BENCHMARK_KIND,
    SPEC_GRID,
    load_sweep_equity,
    load_sweep_returns,
    load_sweep_summary,
)
from ..strategies.benchmarks import build_benchmark_returns

FIG_DIR = Path("results/figures")

_PALETTE = [
    "#1f3a68",  # navy
    "#8c2f39",  # oxblood
    "#4b5358",  # slate
    "#b08a2e",  # gold
    "#3f6e57",  # teal green
    "#6b3e75",  # plum
    "#a9b4c2",  # mist
]

STRATEGY_LABELS = {
    "rate_residual_carry": "Strategy one. Rates residual carry",
    "oil_reer_overlay": "Strategy two. Oil conditional REER overlay",
    "regime_volatility_overlay": "Strategy three. Regime volatility overlay",
}


def _set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    })


def _trim_index(series: pd.Series) -> pd.Series:
    """Remove leading NaN values. Keep the original index and dtype."""
    s = series.copy()
    s = s.dropna()
    return s


def _fig_equity_panel(strategy_name: str, panel: pd.DataFrame) -> Path:
    """Panel layout with one subplot per specification against the benchmark.

    Each subplot shows the strategy equity curve and the benchmark
    equity curve on the same axis. The x axis starts at the first month
    where the strategy has data.
    """
    _set_style()
    model_ids = SPEC_GRID[strategy_name]
    benchmark_kind = BENCHMARK_KIND[strategy_name]
    bench_returns = build_benchmark_returns(panel, benchmark_kind).dropna()

    n = len(model_ids)
    ncols = 3 if n >= 3 else n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows),
                             sharey=True, squeeze=False)

    for i, mid in enumerate(model_ids):
        ax = axes[i // ncols][i % ncols]
        try:
            strat_returns = load_sweep_returns(strategy_name, mid)
        except FileNotFoundError:
            ax.axis("off")
            continue
        strat_returns = _trim_index(strat_returns)
        if strat_returns.empty:
            ax.axis("off")
            continue

        # Align benchmark with strategy window.
        first = strat_returns.index.min()
        last = strat_returns.index.max()
        bench_window = bench_returns.loc[first:last]
        strat_eq = (1.0 + strat_returns.fillna(0.0)).cumprod()
        bench_eq = (1.0 + bench_window.fillna(0.0)).cumprod()

        ax.plot(strat_eq.index, strat_eq.values, color=_PALETTE[i % len(_PALETTE)],
                linewidth=1.7, label=f"Model {mid}")
        ax.plot(bench_eq.index, bench_eq.values, color="black",
                linewidth=1.3, linestyle="--", label=f"Benchmark")
        ax.axhline(1.0, color="gray", linewidth=0.7, alpha=0.4)
        ax.set_title(f"Model {mid}")
        ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(0)
        if i % ncols == 0:
            ax.set_ylabel("Equity index, start = 1")
        ax.legend(loc="best", fontsize=8)

    # Hide empty axes.
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(f"Cumulative returns against benchmark ({benchmark_kind}). {STRATEGY_LABELS[strategy_name]}",
                 fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"figure_strategy_{strategy_name}_equity_panel.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_excess_cumulative(strategy_name: str, panel: pd.DataFrame) -> Path:
    """Single plot of cumulative excess return (strategy minus benchmark).

    This figure gives the cleanest possible view of outperformance. A
    rising line means the strategy is beating the benchmark. A falling
    line means the benchmark is winning.
    """
    _set_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    benchmark_kind = BENCHMARK_KIND[strategy_name]
    bench_returns = build_benchmark_returns(panel, benchmark_kind).dropna()

    for i, mid in enumerate(SPEC_GRID[strategy_name]):
        try:
            strat = _trim_index(load_sweep_returns(strategy_name, mid))
        except FileNotFoundError:
            continue
        if strat.empty:
            continue
        window_bench = bench_returns.loc[strat.index.min():strat.index.max()]
        excess = (strat.fillna(0.0) - window_bench.fillna(0.0))
        cum_excess = excess.cumsum()
        ax.plot(cum_excess.index, cum_excess.values,
                color=_PALETTE[i % len(_PALETTE)], linewidth=1.6,
                label=f"Model {mid}")

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title(f"Cumulative excess return over benchmark ({benchmark_kind}). {STRATEGY_LABELS[strategy_name]}")
    ax.set_ylabel("Cumulative excess return, sum of monthly")
    ax.yaxis.set_major_formatter(lambda x, _: f"{100*x:+.0f}%")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(ncol=4, loc="best", fontsize=9)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"figure_strategy_{strategy_name}_excess_cumulative.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_rolling_ir_panel(strategy_name: str, panel: pd.DataFrame, window_months: int = 36) -> Path:
    """Rolling IR plot with panels and tight x axis per specification."""
    _set_style()
    model_ids = SPEC_GRID[strategy_name]
    benchmark_returns = build_benchmark_returns(panel, BENCHMARK_KIND[strategy_name])

    n = len(model_ids)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows),
                             sharey=True, squeeze=False)

    for i, mid in enumerate(model_ids):
        ax = axes[i // ncols][i % ncols]
        try:
            r = _trim_index(load_sweep_returns(strategy_name, mid))
        except FileNotFoundError:
            ax.axis("off")
            continue
        if r.empty:
            ax.axis("off")
            continue
        ir = rolling_information_ratio(r, benchmark_returns, window_months=window_months).dropna()
        if ir.empty:
            ax.set_title(f"Model {mid} (no window)")
            continue
        ax.plot(ir.index, ir.values, color=_PALETTE[i % len(_PALETTE)],
                linewidth=1.7, label=f"Model {mid}")
        ax.fill_between(ir.index, ir.values, 0.0, where=(ir.values > 0),
                        interpolate=True, color=_PALETTE[i % len(_PALETTE)], alpha=0.22)
        ax.fill_between(ir.index, ir.values, 0.0, where=(ir.values <= 0),
                        interpolate=True, color=_PALETTE[i % len(_PALETTE)], alpha=0.08)
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title(f"Model {mid}")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i % ncols == 0:
            ax.set_ylabel("Information ratio")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(f"Rolling {window_months} month information ratio. {STRATEGY_LABELS[strategy_name]}",
                 fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()
    out = FIG_DIR / f"figure_strategy_{strategy_name}_rolling_ir_panel.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_drawdown_panel(strategy_name: str) -> Path:
    """Drawdown panel, one subplot per specification."""
    _set_style()
    model_ids = SPEC_GRID[strategy_name]
    n = len(model_ids)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.4 * nrows),
                             sharey=True, squeeze=False)

    for i, mid in enumerate(model_ids):
        ax = axes[i // ncols][i % ncols]
        try:
            r = _trim_index(load_sweep_returns(strategy_name, mid))
        except FileNotFoundError:
            ax.axis("off")
            continue
        if r.empty:
            ax.axis("off")
            continue
        dd = drawdown(r).dropna()
        ax.fill_between(dd.index, dd.values, 0.0,
                        color=_PALETTE[i % len(_PALETTE)], alpha=0.3)
        ax.plot(dd.index, dd.values, color=_PALETTE[i % len(_PALETTE)], linewidth=1.3)
        ax.set_title(f"Model {mid}")
        ax.yaxis.set_major_formatter(lambda x, _: f"{x*100:.0f}%")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i % ncols == 0:
            ax.set_ylabel("Drawdown")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(f"Drawdown by specification. {STRATEGY_LABELS[strategy_name]}",
                 fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()
    out = FIG_DIR / f"figure_strategy_{strategy_name}_drawdown_panel.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_specification_heatmap() -> Path:
    _set_style()
    summary = load_sweep_summary()
    pivot = summary.pivot_table(index="strategy", columns="model_id",
                                values="information_ratio")
    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    cmap = plt.get_cmap("RdBu")
    vmax = max(0.6, float(np.abs(pivot.values).max())) if pivot.size else 0.6
    im = ax.imshow(pivot.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"M{int(m)}" for m in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([STRATEGY_LABELS[s].split(".")[0] for s in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                color = "white" if abs(val) > 0.6 * vmax else "black"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                        fontsize=10, color=color)
    ax.set_title("Information ratio by strategy and specification")
    fig.colorbar(im, ax=ax, pad=0.02).set_label("Information ratio")
    fig.tight_layout()
    out = FIG_DIR / "figure_strategy_specification_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_consistency_heatmap() -> Path:
    _set_style()
    summary = load_sweep_summary()
    pivot = summary.pivot_table(index="strategy", columns="model_id",
                                values="proportion_3y_windows_outperforming")
    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    cmap = plt.get_cmap("RdYlGn")
    im = ax.imshow(pivot.values, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"M{int(m)}" for m in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([STRATEGY_LABELS[s].split(".")[0] for s in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                color = "white" if val < 0.35 or val > 0.65 else "black"
                ax.text(j, i, f"{val*100:.0f}%", ha="center", va="center",
                        fontsize=10, color=color)
    ax.set_title("Proportion of rolling three year windows beating the benchmark")
    fig.colorbar(im, ax=ax, pad=0.02).set_label("Share of windows")
    fig.tight_layout()
    out = FIG_DIR / "figure_strategy_consistency_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _fig_rolling_ir_stability() -> Path:
    """Box-and-whisker of rolling IR distributions by (strategy, spec).

    Each box summarises the distribution of thirty-six month rolling
    information ratios across the whole sample. Median, quartiles,
    and extremes are visible. This is the strongest visual evidence for
    or against consistent outperformance.
    """
    _set_style()
    summary_path = Path("results/tables/table_strategies_rolling_stability.csv")
    if not summary_path.exists():
        return None
    df = pd.read_csv(summary_path)
    # Group by strategy for plotting order.
    fig, ax = plt.subplots(figsize=(11, 4.2))
    positions = []
    labels = []
    colors = []
    strategy_colors = {
        "rate_residual_carry": "#1f3a68",
        "oil_reer_overlay": "#8c2f39",
        "regime_volatility_overlay": "#3f6e57",
    }
    pos = 0
    separators = []
    for strategy_name in ("rate_residual_carry", "oil_reer_overlay", "regime_volatility_overlay"):
        sub = df[df["strategy"] == strategy_name].sort_values("model_id")
        for _, row in sub.iterrows():
            positions.append(pos)
            labels.append(f"M{int(row['model_id'])}")
            colors.append(strategy_colors[strategy_name])
            pos += 1
        separators.append(pos - 0.5)
        pos += 1

    # Build whisker geometry from available summary statistics.
    for i, (_, row) in enumerate(pd.concat([
        df[df["strategy"] == s].sort_values("model_id")
        for s in ("rate_residual_carry", "oil_reer_overlay", "regime_volatility_overlay")
    ]).iterrows()):
        p = positions[i]
        c = colors[i]
        lo = row["min_rolling_ir"]
        hi = row["max_rolling_ir"]
        mid = row["mean_rolling_ir"]
        ax.plot([p, p], [lo, hi], color=c, linewidth=1.5)
        ax.plot([p - 0.2, p + 0.2], [lo, lo], color=c, linewidth=1.5)
        ax.plot([p - 0.2, p + 0.2], [hi, hi], color=c, linewidth=1.5)
        ax.scatter([p], [mid], color=c, s=40, zorder=3)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rolling 36 month IR")
    # Add group labels.
    ax.text(1.5, ax.get_ylim()[1] * 0.95, "Strategy one",
            ha="center", fontsize=10, color=strategy_colors["rate_residual_carry"])
    ax.text(9, ax.get_ylim()[1] * 0.95, "Strategy two",
            ha="center", fontsize=10, color=strategy_colors["oil_reer_overlay"])
    ax.text(13, ax.get_ylim()[1] * 0.95, "Strategy three",
            ha="center", fontsize=10, color=strategy_colors["regime_volatility_overlay"])
    for sep in separators[:-1]:
        ax.axvline(sep, color="gray", linewidth=0.6, linestyle=":")
    ax.set_title("Distribution of rolling 36 month information ratio. Min, mean, max shown")
    fig.tight_layout()
    out = FIG_DIR / "figure_strategy_rolling_ir_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_all(panel: pd.DataFrame, window_months: int = 36) -> list[Path]:
    outputs: list[Path] = []
    for strategy_name in SPEC_GRID.keys():
        outputs.append(_fig_equity_panel(strategy_name, panel))
        outputs.append(_fig_excess_cumulative(strategy_name, panel))
        outputs.append(_fig_rolling_ir_panel(strategy_name, panel, window_months))
        outputs.append(_fig_drawdown_panel(strategy_name))
    outputs.append(_fig_specification_heatmap())
    outputs.append(_fig_consistency_heatmap())
    outputs.append(_fig_rolling_ir_stability())
    return outputs
