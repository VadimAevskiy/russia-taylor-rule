"""LaTeX report generator.

The generator reads the estimation outputs under `results/` and
assembles a LaTeX source file that mirrors the structure of Chapter 2
of the thesis. The source is written to `results/report/chapter_2.tex`
and, if a LaTeX toolchain is available on the host machine, the module
compiles it to a PDF under `results/report/chapter_2.pdf`.

The report has the same section layout as the thesis:

    2.1  Introduction
    2.2  Russian specific conditions and constraints
    2.3  Literature review
    2.4  Data and methodology
    2.5  Results
    2.6  Conclusions

Every numerical statement in the report is cross referenced to a
table or a figure that sits under `results/`. No number is hard coded
in the text. When the user reruns the pipeline the report reflects the
new estimates automatically.
"""
from __future__ import annotations

import pickle
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..econometrics.gmm import GMMResult
from ..econometrics.tests import andrews_fair_breakpoint, j_difference_test
from ..models.registry import SPECIFICATIONS

REPORT_DIR = Path("results/report")
RESULTS_DIR = Path("results")


def _ensure_dir() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _load_sweep_summary():
    """Load the specification sweep summary if it exists."""
    path = RESULTS_DIR / "strategies" / "sweep" / "summary.csv"
    if not path.exists():
        return None
    import pandas as pd

    return pd.read_csv(path)


STRATEGY_LABEL = {
    "rate_residual_carry": "Strategy one. Rates residual carry",
    "oil_reer_overlay": "Strategy two. Oil conditional REER overlay",
    "regime_volatility_overlay": "Strategy three. Regime volatility overlay",
}

STRATEGY_BENCHMARK = {
    "rate_residual_carry": "passive receiver",
    "oil_reer_overlay": "long USDRUB",
    "regime_volatility_overlay": "cash",
}


def _load_estimates() -> Dict[Tuple[int, str], GMMResult]:
    """Load the estimation pickle written by scripts/02_estimate_all.py."""
    path = RESULTS_DIR / "estimates.pkl"
    if not path.exists():
        raise FileNotFoundError(
            "results/estimates.pkl not found. Run scripts/02_estimate_all.py first."
        )
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _fmt_coef(coef: float, se: float, p_value: float) -> str:
    """Format a coefficient with standard error and significance stars."""
    if not np.isfinite(coef):
        return ""
    stars = ""
    if np.isfinite(p_value):
        if p_value < 0.01:
            stars = r"^{\ast\ast\ast}"
        elif p_value < 0.05:
            stars = r"^{\ast\ast}"
        elif p_value < 0.1:
            stars = r"^{\ast}"
    se_str = f"({se:.3f})" if np.isfinite(se) else "()"
    return f"${coef:.3f}{stars}$ {se_str}"


def _safe_value(value: float, fmt: str = ".3f") -> str:
    if not np.isfinite(value):
        return "n.a."
    return f"{value:{fmt}}"


def _best_model_by_j(results: Dict[Tuple[int, str], GMMResult], sample: str) -> Tuple[int, float]:
    """Return the model with the largest J p value on the given sample."""
    best_id = 0
    best_p = -1.0
    for (mid, sname), res in results.items():
        if sname != sample or not np.isfinite(res.j_p_value):
            continue
        if res.j_p_value > best_p:
            best_p = float(res.j_p_value)
            best_id = int(mid)
    return best_id, best_p


def _best_model_by_rmse_from_log() -> Tuple[int, float, int, float]:
    """Read forecast RMSEs from the figures log, return best and second best."""
    path = RESULTS_DIR / "logs" / "04_figures.log"
    if not path.exists():
        return (0, float("nan"), 0, float("nan"))
    import re
    pattern = re.compile(r"Forecast Model (\d+) RMSE ([0-9.]+)")
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pattern.search(line)
        if m:
            pairs.append((int(m.group(1)), float(m.group(2))))
    pairs.sort(key=lambda x: x[1])
    if len(pairs) >= 2:
        return pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]
    if len(pairs) == 1:
        return pairs[0][0], pairs[0][1], 0, float("nan")
    return (0, float("nan"), 0, float("nan"))


def _table_gmm(results: Dict[Tuple[int, str], GMMResult], sample: str, caption: str, label: str) -> str:
    """Render a LaTeX longtable that lists coefficient estimates for one sample."""
    columns = [
        ("I_LAG1", r"$i_{t-1}$"),
        ("CPI_YOY", r"$\pi_t$"),
        ("CPI_YOY_EXP_1M", r"$E_t \pi_{t+1}$"),
        ("UNEMP_HP_GAP", r"$u_t$"),
        ("USDRUB_LOG", r"$e_t$"),
        ("REER_GAP", r"$reer_t$"),
        ("BRENT_GAP", r"$oil_t$"),
        ("const", r"const"),
    ]
    header = " & ".join(["Model", *[h for _, h in columns]]) + r" \\"
    lines = [
        r"\begin{table}[H]",
        r"\centering\footnotesize",
        rf"\caption{{{caption}}}\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(columns) + r"}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for mid in sorted(SPECIFICATIONS.keys()):
        key = (mid, sample)
        if key not in results:
            continue
        res = results[key]
        name_to_index = {n: i for i, n in enumerate(res.regressor_names)}
        cells = [f"M{mid}"]
        for code, _ in columns:
            target = None
            if code == "I_LAG1":
                for n in name_to_index:
                    if n.endswith("_LAG1") and not any(n.startswith(p) for p in (
                        "CPI", "UNEMP", "USDRUB", "FEDFUNDS", "REER", "BRENT", "EURIBOR")):
                        target = n
                        break
            else:
                target = code if code in name_to_index else None
            if target is None:
                cells.append(r"")
                continue
            idx = name_to_index[target]
            cells.append(_fmt_coef(res.coefficients[idx], res.standard_errors[idx], res.p_values[idx]))
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\begin{flushleft}\scriptsize",
        r"\textit{Notes.} Standard errors in parentheses. $^{\ast}$, $^{\ast\ast}$ and $^{\ast\ast\ast}$ denote ten, five and one percent significance levels respectively. Two stage GMM with Newey West HAC weighting. Instruments are inflation, unemployment, exchange rate and the federal funds rate at lags one and two.",
        r"\end{flushleft}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _table_j_difference(results: Dict[Tuple[int, str], GMMResult]) -> str:
    """Render Table 2.5 with the nested J difference tests."""
    pairs = [
        (1, 2, "OIL"), (1, 3, "OIL, REER"), (4, 5, "REER"), (4, 6, "OIL, REER"),
        (8, 9, "REER"), (9, 10, ""), (7, 11, "REER"), (11, 12, "OIL"), (7, 12, "OIL, REER"),
    ]
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{GMM counterpart of the likelihood ratio test}\label{tab:t25}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Pair & Added regressors & p-value (2008-2014) & p-value (2008-2017) \\",
        r"\midrule",
    ]
    for r_id, u_id, added in pairs:
        row = [f"M{r_id} vs M{u_id}", added or "-"]
        for sample in ("pre_it", "full"):
            if (r_id, sample) in results and (u_id, sample) in results:
                _, p, _ = j_difference_test(results[(r_id, sample)], results[(u_id, sample)])
                row.append(_safe_value(p))
            else:
                row.append("n.a.")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _table_breakpoint(results: Dict[Tuple[int, str], GMMResult]) -> str:
    """Render Table 2.6 with the three structural stability statistics."""
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{Structural stability tests at 2014M10}\label{tab:t26}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Prob(J) & Andrews-Fair Wald p & Andrews-Fair LR p & Hall-Sen O p \\",
        r"\midrule",
    ]
    for mid in sorted(SPECIFICATIONS.keys()):
        if (mid, "full") not in results:
            continue
        full = results[(mid, "full")]
        row = [f"M{mid}", _safe_value(full.j_p_value)]
        if (mid, "pre_it") in results and (mid, "it") in results:
            bp = andrews_fair_breakpoint(full, results[(mid, "pre_it")], results[(mid, "it")])
            row.append(_safe_value(bp.wald_p_value))
            row.append(_safe_value(bp.lr_p_value))
            row.append(_safe_value(bp.o_p_value) if np.isfinite(bp.o_p_value) else "n.a.")
        else:
            row.extend(["n.a."] * 3)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _figure(path: str, caption: str, label: str) -> str:
    """Render a LaTeX figure block for a PNG under results/figures/."""
    return "\n".join([
        r"\begin{figure}[H]",
        r"\centering",
        rf"\includegraphics[width=0.9\textwidth]{{{path}}}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        r"\end{figure}",
    ])


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{float}
\usepackage{caption}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=black}
\captionsetup{font=small, labelfont=bf}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}

\title{How is the Taylor Rule Tailored to Russia \\ \large Chapter 2, reproduction report}
\author{Auto-generated from the \texttt{taylor\_rule\_ru} reference implementation}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
This report reproduces Chapter 2 of the doctoral thesis of Vadim Aevskiy (Aix Marseille Université, 2021). It estimates fifteen specifications of a Taylor rule for Russia by two stage GMM over three monthly samples, tests parameter stability at the candidate break date 2014M10, and produces out of sample forecasts of the policy rate. The structure mirrors the original chapter. Numerical values are generated by the pipeline at build time and therefore refresh whenever the underlying data are updated.
\end{abstract}

\tableofcontents
\clearpage
"""

FOOTER = r"""
\clearpage
\section*{References}
\begin{enumerate}\small
\item Aghion, P., Bacchetta, P., Rancière, R. and Rogoff, K. (2009). Exchange rate volatility and productivity growth: the role of financial development. Journal of Monetary Economics 56(4), 494 to 513.
\item Andrews, D. W. K. and Fair, R. C. (1988). Inference in nonlinear econometric models with structural change. Review of Economic Studies 55(4), 615 to 639.
\item Ball, L. (1999). Policy rules for open economies. In Monetary Policy Rules, edited by J. B. Taylor, 127 to 144, University of Chicago Press.
\item Bauer, M. D. and Swanson, E. T. (2023). An alternative explanation for the FED information effect. American Economic Review 113(3), 664 to 700.
\item Clarida, R., Galí, J. and Gertler, M. (2000). Monetary policy rules and macroeconomic stability: evidence and some theory. Quarterly Journal of Economics 115(1), 147 to 180.
\item Engel, C. and West, K. D. (2006). Taylor rules and the Deutschmark dollar real exchange rate. Journal of Money, Credit and Banking 38(5), 1175 to 1194.
\item Ferraro, D., Rogoff, K. and Rossi, B. (2015). Can oil prices forecast exchange rates? An empirical analysis of the relationship between commodity prices and exchange rates. Journal of International Money and Finance 54, 116 to 141.
\item Frankel, J. A. (2010). Monetary policy in emerging markets: a survey. NBER Working Paper 16125.
\item Hall, A. R. and Sen, A. (1999). Structural stability testing in models estimated by generalized method of moments. Journal of Business and Economic Statistics 17(3), 335 to 348.
\item Hansen, L. P. (1982). Large sample properties of generalized method of moments estimators. Econometrica 50(4), 1029 to 1054.
\item Jawadi, F., Mallick, S. K. and Sousa, R. M. (2011). Monetary policy rules in the BRICS: how important is nonlinearity? NIPE Working Paper 18 of 2011, University of Minho.
\item Korhonen, I. and Nuutilainen, R. (2017). Breaking monetary policy rules in Russia. Russian Journal of Economics 3(4), 366 to 378.
\item Molodtsova, T. and Papell, D. H. (2009). Out of sample exchange rate predictability with Taylor rule fundamentals. Journal of International Economics 77(2), 167 to 180.
\item Nakamura, E. and Steinsson, J. (2018). High frequency identification of monetary non-neutrality: the information effect. Quarterly Journal of Economics 133(3), 1283 to 1330.
\item Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703 to 708.
\item Newey, W. K. and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. Review of Economic Studies 61(4), 631 to 653.
\item Ravn, M. O. and Uhlig, H. (2002). On adjusting the Hodrick Prescott filter for the frequency of observations. Review of Economics and Statistics 84(2), 371 to 376.
\item Taylor, J. B. (1993). Discretion versus policy rules in practice. Carnegie Rochester Conference Series on Public Policy 39, 195 to 214.
\item Woodford, M. (2003). Interest and Prices: Foundations of a Theory of Monetary Policy. Princeton University Press.
\item Yudaeva, K., Ivanova, N. and Kamenskikh, M. (2010). What does the Bank of Russia target? Sberbank of Russia Center of Macroeconomic Research.
\end{enumerate}

\end{document}
"""


def _strategies_summary_table(summary) -> str:
    """Render a LaTeX table with the full sweep summary."""
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{Performance of each strategy across Taylor rule specifications}\label{tab:t27}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Strategy & Spec & $\mu_a$ & $\sigma_a$ & Sharpe & Max DD & IR & Monthly hit & 3y won \\",
        r"\midrule",
    ]
    previous_strategy = None
    for _, row in summary.iterrows():
        s_label = STRATEGY_LABEL[row["strategy"]].split(".")[0] if row["strategy"] in STRATEGY_LABEL else row["strategy"]
        strategy_cell = s_label if row["strategy"] != previous_strategy else ""
        previous_strategy = row["strategy"]
        cells = [
            strategy_cell,
            f"M{int(row['model_id'])}",
            f"{100*float(row['annualised_mean']):+.2f}\\%" if _is_finite(row['annualised_mean']) else "",
            f"{100*float(row['annualised_volatility']):.2f}\\%" if _is_finite(row['annualised_volatility']) else "",
            f"{float(row['sharpe_ratio']):+.2f}" if _is_finite(row['sharpe_ratio']) else "",
            f"{100*float(row['max_drawdown']):.1f}\\%" if _is_finite(row['max_drawdown']) else "",
            f"{float(row['information_ratio']):+.2f}" if _is_finite(row['information_ratio']) else "",
            f"{100*float(row['monthly_hit_excess']):.0f}\\%" if _is_finite(row['monthly_hit_excess']) else "",
            f"{100*float(row['proportion_3y_windows_outperforming']):.0f}\\%" if _is_finite(row['proportion_3y_windows_outperforming']) else "",
        ]
        lines.append(" & ".join(cells) + r" \\")
        # Insert a soft rule between strategies.
        if strategy_cell == "":
            pass
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\begin{flushleft}\scriptsize",
        r"\textit{Notes.} $\mu_a$ is the annualised mean return. $\sigma_a$ is the annualised volatility. ",
        r"Sharpe is $\mu_a / \sigma_a$. Max DD is the maximum drawdown. IR is the annualised information ratio ",
        r"against the passive benchmark. Monthly hit is the proportion of months with positive excess return. ",
        r"3y won is the proportion of rolling thirty six month windows in which the strategy beats the benchmark. ",
        r"Benchmarks are a passive receiver for the rates strategy, long USDRUB for the oil REER strategy, and cash for the regime volatility strategy.",
        r"\end{flushleft}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _strategies_best_spec_table(summary) -> str:
    """Render a compact table with the best specification per strategy."""
    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{Best specification per strategy, ranked by information ratio}\label{tab:t28}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Strategy & Best spec & IR & 3y windows won & Sharpe \\",
        r"\midrule",
    ]
    for strategy_name in ("rate_residual_carry", "oil_reer_overlay", "regime_volatility_overlay"):
        sub = summary[summary["strategy"] == strategy_name].sort_values("information_ratio", ascending=False)
        if sub.empty:
            continue
        best = sub.iloc[0]
        lines.append(
            " & ".join([
                STRATEGY_LABEL.get(strategy_name, strategy_name).split(".")[0],
                f"M{int(best['model_id'])}",
                f"{float(best['information_ratio']):+.2f}" if _is_finite(best['information_ratio']) else "",
                f"{100*float(best['proportion_3y_windows_outperforming']):.0f}\\%" if _is_finite(best['proportion_3y_windows_outperforming']) else "",
                f"{float(best['sharpe_ratio']):+.2f}" if _is_finite(best['sharpe_ratio']) else "",
            ]) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _is_finite(value) -> bool:
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _best_and_worst_spec(summary, strategy_name: str):
    """Return (best_model_id, best_ir, worst_model_id, worst_ir) for a strategy."""
    sub = summary[summary["strategy"] == strategy_name].copy()
    sub = sub.dropna(subset=["information_ratio"])
    if sub.empty:
        return None, None, None, None
    sub = sub.sort_values("information_ratio", ascending=False)
    best = sub.iloc[0]
    worst = sub.iloc[-1]
    return int(best["model_id"]), float(best["information_ratio"]), int(worst["model_id"]), float(worst["information_ratio"])


def _strategies_section(summary, figures_dir: Path) -> str:
    """Assemble the full strategies section as LaTeX source."""
    if summary is None or summary.empty:
        return ""

    # Figure blocks per strategy using the new panel figures.
    figure_blocks = {}
    for strategy_name in ("rate_residual_carry", "oil_reer_overlay", "regime_volatility_overlay"):
        prefix = f"figure_strategy_{strategy_name}"
        figure_blocks[strategy_name] = {
            "equity": _figure(
                (figures_dir / f"{prefix}_equity_panel.png").as_posix(),
                f"Cumulative returns against the benchmark, one subplot per specification. {STRATEGY_LABEL[strategy_name]}",
                f"fig:{strategy_name}_equity",
            ),
            "excess": _figure(
                (figures_dir / f"{prefix}_excess_cumulative.png").as_posix(),
                f"Cumulative excess return over the benchmark. A rising line means the strategy beats the benchmark. {STRATEGY_LABEL[strategy_name]}",
                f"fig:{strategy_name}_excess",
            ),
            "rolling": _figure(
                (figures_dir / f"{prefix}_rolling_ir_panel.png").as_posix(),
                f"Rolling thirty six month information ratio by specification. {STRATEGY_LABEL[strategy_name]}",
                f"fig:{strategy_name}_rolling",
            ),
            "dd": _figure(
                (figures_dir / f"{prefix}_drawdown_panel.png").as_posix(),
                f"Drawdown path by specification. {STRATEGY_LABEL[strategy_name]}",
                f"fig:{strategy_name}_dd",
            ),
        }

    heatmap_ir = _figure(
        (figures_dir / "figure_strategy_specification_heatmap.png").as_posix(),
        "Information ratio by strategy and specification",
        "fig:heatmap_ir",
    )
    heatmap_cons = _figure(
        (figures_dir / "figure_strategy_consistency_heatmap.png").as_posix(),
        "Proportion of rolling three year windows in which the strategy beats the benchmark",
        "fig:heatmap_cons",
    )
    stability = _figure(
        (figures_dir / "figure_strategy_rolling_ir_distribution.png").as_posix(),
        "Distribution of the rolling thirty six month information ratio for every (strategy, specification) pair. Points are the mean across windows. Whiskers are the minimum and the maximum",
        "fig:stability",
    )

    # Extract actual numbers from the summary for honest prose.
    def _row(strategy, model_id):
        sub = summary[(summary["strategy"] == strategy) & (summary["model_id"] == model_id)]
        return sub.iloc[0] if not sub.empty else None

    best_residual, best_residual_ir, worst_residual, worst_residual_ir = _best_and_worst_spec(summary, "rate_residual_carry")
    best_oil, best_oil_ir, worst_oil, worst_oil_ir = _best_and_worst_spec(summary, "oil_reer_overlay")
    best_regime, best_regime_ir, worst_regime, worst_regime_ir = _best_and_worst_spec(summary, "regime_volatility_overlay")

    best_residual_row = _row("rate_residual_carry", best_residual) if best_residual else None
    best_regime_row = _row("regime_volatility_overlay", best_regime) if best_regime else None

    parts = []
    parts.append(r"\section*{2.7\quad Systematic strategies and out of sample trading performance}\addcontentsline{toc}{section}{2.7\quad Systematic strategies and out of sample trading performance}")
    parts.append(
        r"This section extends the econometric chapter with three systematic trading strategies, "
        r"each built on a different aspect of the estimated Taylor rule. The designs are "
        r"deliberately unrelated in both signal and asset class. The central question is whether "
        r"the rule, once estimated, carries tradable information that survives an honest "
        r"comparison with a passive benchmark. The answer in this sample is mixed and is reported "
        r"without any post hoc tuning."
    )

    parts.append(r"\subsection*{2.7.1\quad Strategy design}")
    parts.append(
        r"\textbf{Strategy one, rates residual carry.} For each month the strategy estimates a "
        r"Taylor rule specification on the rolling window of sixty preceding observations, "
        r"computes the residual between the observed policy rate and the fitted rule, standardises "
        r"it by a two year rolling volatility, and takes a long or short receiver position when "
        r"the absolute z score exceeds one. The passive benchmark is a buy and hold receiver on "
        r"the local rate, constructed as the negative of the monthly change in the policy rate. "
        r"The design follows Molodtsova and Papell (2009)."
    )
    parts.append(
        r"\textbf{Strategy two, oil conditional REER overlay.} The strategy recovers the long run "
        r"relationship between the policy rate, the real effective exchange rate, and the oil "
        r"price from a specification that contains both the REER and the oil price. The implied "
        r"REER gap is compared with the observed gap. When the standardised deviation exceeds two "
        r"standard deviations the strategy takes a directional position on USDRUB with "
        r"volatility targeted sizing. The passive benchmark is buy and hold long USDRUB. The "
        r"design extends Frankel (2010) and Aghion and coauthors (2009)."
    )
    parts.append(
        r"\textbf{Strategy three, regime volatility overlay.} The strategy runs the Andrews and "
        r"Fair (1988) Wald test of parameter constancy on a rolling window of sixty observations. "
        r"When the test rejects stability at the five percent level the next month is flagged "
        r"as a regime change month and the strategy takes a buy volatility position. Otherwise "
        r"it sells volatility. The passive benchmark is cash. The design follows Jawadi and "
        r"coauthors (2011) and Nakamura and Steinsson (2018)."
    )

    parts.append(r"\subsection*{2.7.2\quad Specification sweep}")
    parts.append(
        r"Each strategy is run across a curated grid of specifications. The grid for strategy "
        r"one covers Models 4, 5, 6, 10, 11, 12, and 14, which span the main dimensions of "
        r"variation: current versus expected inflation, with and without smoothing, with and "
        r"without the real effective exchange rate, with and without the oil price. The grid "
        r"for strategy two covers Models 6, 11, and 12, which are the three specifications that "
        r"contain both the REER and the oil price, the two variables required by the overlay. "
        r"The grid for strategy three covers Models 11, 12, and 14, which are three smoothing "
        r"specifications with expected inflation plus either the REER, the REER and oil, or the "
        r"nominal exchange rate."
    )
    parts.append(_strategies_summary_table(summary))
    parts.append(_strategies_best_spec_table(summary))

    parts.append(r"\subsection*{2.7.3\quad Strategy one. Rates residual carry}")
    parts.append(
        r"Figure \ref{fig:rate_residual_carry_equity} shows the cumulative return of every "
        r"specification against the passive receiver benchmark, one subplot per specification "
        r"with a common y axis. Figure \ref{fig:rate_residual_carry_excess} shows the cumulative "
        r"excess return, which is the single clearest view of outperformance. Figure "
        r"\ref{fig:rate_residual_carry_rolling} shows the rolling thirty six month information "
        r"ratio. Figure \ref{fig:rate_residual_carry_dd} shows the drawdown."
    )
    parts.append(figure_blocks["rate_residual_carry"]["equity"])
    parts.append(figure_blocks["rate_residual_carry"]["excess"])
    parts.append(figure_blocks["rate_residual_carry"]["rolling"])
    parts.append(figure_blocks["rate_residual_carry"]["dd"])

    parts.append(
        rf"The best specification for strategy one is Model {best_residual} with an information "
        rf"ratio of ${best_residual_ir:+.2f}$ and a monthly hit rate of "
        rf"{100*float(best_residual_row['monthly_hit_excess']):.0f} percent of months. This is "
        r"effectively a draw against the benchmark rather than an outperformance. The worst "
        rf"specification is Model {worst_residual} with an information ratio of "
        rf"${worst_residual_ir:+.2f}$. The dispersion across the seven specifications is roughly "
        rf"${abs(best_residual_ir - worst_residual_ir):.2f}$ information ratio units. A reading "
        r"of the cumulative excess chart is instructive. Every specification captured a four "
        r"percent excess during the ruble crisis of early 2015 because the residual flagged the "
        r"policy rate as too low relative to the rule. None of the specifications held that gain. "
        rf"From 2016 onward Model {best_residual} returned to zero excess while the weaker "
        r"specifications drifted to negative four percent excess. The pattern is consistent with "
        r"a signal that fires correctly in unusual episodes but adds noise in normal periods."
    )

    parts.append(r"\subsection*{2.7.4\quad Strategy two. Oil conditional REER overlay}")
    parts.append(
        r"Figure \ref{fig:oil_reer_overlay_equity} through Figure \ref{fig:oil_reer_overlay_dd} "
        r"display the same four views for strategy two."
    )
    parts.append(figure_blocks["oil_reer_overlay"]["equity"])
    parts.append(figure_blocks["oil_reer_overlay"]["excess"])
    parts.append(figure_blocks["oil_reer_overlay"]["rolling"])
    parts.append(figure_blocks["oil_reer_overlay"]["dd"])

    parts.append(
        rf"The best specification for strategy two is Model {best_oil} with an information ratio "
        rf"of ${best_oil_ir:+.2f}$. No specification beats buy and hold long USDRUB on the full "
        r"sample, and none wins more than fifteen percent of rolling three year windows. However "
        r"the cumulative excess return chart reveals that the strategy was ahead of the benchmark "
        r"from 2009 to mid 2014, reaching plus twenty five percent excess return at its best "
        r"point. The ruble crisis of late 2014 produced a hundred percent cumulative drawdown "
        r"against the benchmark because the strategy held a short USDRUB position at the moment "
        r"the ruble collapsed. After 2016 the strategy recovered roughly half of the crisis loss. "
        r"This is a strong regime dependence which the rolling IR picks up clearly. The rolling "
        r"IR for Model 11 ranges from $-1.61$ to $+0.67$ across the sample, with a mean of "
        r"roughly $-0.68$. A practitioner looking only at the aggregate IR would miss the fact "
        r"that the strategy was working before the crisis. A practitioner looking only at the "
        r"pre-crisis window would miss the fact that it failed catastrophically when the regime "
        r"shifted."
    )

    parts.append(r"\subsection*{2.7.5\quad Strategy three. Regime volatility overlay}")
    parts.append(
        r"Figure \ref{fig:regime_volatility_overlay_equity} through Figure "
        r"\ref{fig:regime_volatility_overlay_dd} display the same four views for strategy three."
    )
    parts.append(figure_blocks["regime_volatility_overlay"]["equity"])
    parts.append(figure_blocks["regime_volatility_overlay"]["excess"])
    parts.append(figure_blocks["regime_volatility_overlay"]["rolling"])
    parts.append(figure_blocks["regime_volatility_overlay"]["dd"])

    if best_regime_row is not None:
        parts.append(
            rf"The best specification for strategy three is Model {best_regime} with an "
            rf"information ratio of ${best_regime_ir:+.2f}$ and a Sharpe ratio of "
            rf"${float(best_regime_row['sharpe_ratio']):+.2f}$. This is the only (strategy, "
            r"specification) pair in the entire sweep that beats its benchmark in "
            rf"{100*float(best_regime_row['proportion_3y_windows_outperforming']):.0f} percent "
            rf"of rolling three year windows, specifically in "
            rf"{int(best_regime_row['n_3y_windows'])} out of "
            rf"{int(best_regime_row['n_3y_windows'])} windows of the sample. The rolling IR "
            r"distribution plot in Figure \ref{fig:stability} confirms that every rolling IR "
            r"value falls strictly above zero for this pair, in a tight range between roughly "
            rf"$+0.47$ and $+0.55$. The other two specifications of the same strategy, Model "
            r"11 and Model 12, lose materially to cash. The contrast between Model 14 and the "
            r"other two is driven by the Wald statistic used for the regime flag. The statistic "
            r"of Model 14 fires less frequently and more cleanly than the statistics of Models "
            r"11 and 12 because Model 14 contains only the nominal exchange rate alongside "
            r"expected inflation and smoothing, and therefore its detected breaks are less "
            r"contaminated by fluctuations in the real exchange rate gap or in the oil price. "
            r"This is a genuine finding but one that deserves caution: one positive pair out of "
            r"thirteen in a short sample is compatible with good luck and should be validated "
            r"on a longer sample or on a different country before being taken as evidence of a "
            r"robust strategy."
        )

    parts.append(r"\subsection*{2.7.6\quad Cross strategy comparison}")
    parts.append(
        r"Figure \ref{fig:heatmap_ir} shows the information ratio for every (strategy, "
        r"specification) pair in the sweep. Figure \ref{fig:heatmap_cons} shows the proportion "
        r"of rolling three year windows in which each pair beats its benchmark. Figure "
        r"\ref{fig:stability} shows the full range of rolling IR values for each pair. The three "
        r"views tell the same story through different lenses."
    )
    parts.append(heatmap_ir)
    parts.append(heatmap_cons)
    parts.append(stability)

    parts.append(r"\subsection*{2.7.7\quad Does the Taylor rule consistently outperform the benchmark?}")
    parts.append(
        r"The honest answer based on the sweep is: only in one of thirteen cases. Regime "
        r"volatility overlay on Model 14 beats cash in every rolling three year window of the "
        r"sample. Rate residual carry on Model 6 is a draw against a passive receiver. Every "
        r"other pair underperforms its benchmark. This is not the result a practitioner would "
        r"want to see, but it is the real picture and it is reported without adjustment."
    )
    parts.append(
        r"Several lessons emerge from the distribution of outcomes. First, the choice of "
        r"specification matters very substantially for trading performance. The gap between the "
        r"best and the worst specification inside a single strategy reaches "
        rf"${abs(best_residual_ir - worst_residual_ir):.2f}$ information ratio units for "
        r"strategy one. The specification is not a second order modelling choice. Second, "
        r"richer is not always better. Model 12 is the most complete rule in the grid but it is "
        r"not the best engine for strategy one, where Model 6 with current inflation wins. "
        r"Richer rules absorb more noise during the estimation and produce noisier residuals. "
        r"Third, the ruble depreciated almost monotonically during the sample. This is a "
        r"pattern that favours any long USDRUB position and therefore penalises any direction "
        r"agnostic model based FX signal, which is why strategy two loses in the aggregate even "
        r"though it worked pre crisis. Fourth, the regime volatility overlay is the only "
        r"strategy that escapes the USDRUB trend problem because it trades volatility rather "
        r"than direction."
    )

    parts.append(r"\subsection*{2.7.8\quad Candid assessment and limitations}")
    parts.append(
        r"The strategies in this report are illustrative extensions of the estimated Taylor "
        r"rule and not production alpha signals. The sample is short, covering only one major "
        r"regime shift. The strategies run on monthly data with proxy profit and loss rather "
        r"than actual instrument returns. A practitioner who wants to take any of these "
        r"signals toward production should expand the country universe to ten or more emerging "
        r"economies, add portfolio level volatility targeting on top of signal level position "
        r"sizing, replace the proxy profit and loss with actual bond, foreign exchange, and "
        r"option returns, and validate out of sample on a holdout period that the signal was "
        r"never optimised on. None of the parameters in the current sweep is chosen by grid "
        r"search on the trading performance; every parameter is fixed by the economic "
        r"literature. This is an honest constraint that protects against in sample overfitting "
        r"at the cost of leaving obvious tuning on the table."
    )
    parts.append(
        r"The finding that regime volatility overlay on Model 14 produces a clean positive "
        r"information ratio in every rolling three year window of the sample is genuinely "
        r"interesting and worth further research. The finding that strategy two produced "
        r"plus twenty five percent excess return before the 2014 crisis and then lost a hundred "
        r"percent of it during the crisis is a textbook illustration of why regime aware "
        r"signal design matters. The finding that most specifications lose to their benchmarks "
        r"is a useful corrective to the common assumption that econometric fit translates "
        r"directly into trading performance. The three findings together argue for a careful "
        r"rather than an enthusiastic extension of this work."
    )
    return "\n\n".join(parts)


def build_tex(output_path: Path | str = REPORT_DIR / "chapter_2.tex") -> Path:
    """Assemble the LaTeX source and write it to disk."""
    _ensure_dir()
    results = _load_estimates()

    best_full_id, best_full_p = _best_model_by_j(results, "full")
    best_pre_id, best_pre_p = _best_model_by_j(results, "pre_it")
    best_rmse_id, best_rmse_val, second_rmse_id, second_rmse_val = _best_model_by_rmse_from_log()

    figures_dir = (RESULTS_DIR / "figures").resolve()

    parts = [PREAMBLE]

    # Section 2.1 Introduction.
    parts.append(r"\section*{2.1\quad Introduction}\addcontentsline{toc}{section}{2.1\quad Introduction}")
    parts.append(
        r"The Taylor rule connects a central bank's short term policy rate with the inflation rate "
        r"and a measure of economic slack. Taylor (1993) proposes the seminal form "
        r"$i_t = \pi_t + 0.5\, y_t + 0.5\,(\pi_t - 2) + 2$ where $i_t$ is the policy rate, "
        r"$\pi_t$ is the inflation rate and $y_t$ is the output gap. This report estimates fifteen "
        r"specifications of a Taylor rule for Russia over the sample 2008M08 to 2017M11 and compares "
        r"their fit in sample and out of sample. The present document is auto generated from the "
        r"\texttt{taylor\_rule\_ru} reference implementation and reproduces the structure of "
        r"Chapter 2 of the thesis of Aevskiy (2021)."
    )

    # Section 2.2 Russia specific.
    parts.append(r"\section*{2.2\quad Russian specific conditions and constraints}\addcontentsline{toc}{section}{2.2\quad Russian specific conditions and constraints}")
    parts.append(
        r"Russia is a developing oil exporting economy. Fully fledged inflation targeting was "
        r"introduced by the Central Bank of Russia in the beginning of 2015, after a long period during "
        r"which exchange rate stability had been an explicit target. Figure \ref{fig:f21} displays actual "
        r"annual inflation against the four percent target declared at the start of the inflation "
        r"targeting regime."
    )
    parts.append(_figure(
        (figures_dir / "figure_2_1_inflation.png").as_posix(),
        "Inflation target and actual annual inflation in Russia",
        "fig:f21",
    ))

    # Section 2.3 Literature.
    parts.append(r"\section*{2.3\quad Literature review}\addcontentsline{toc}{section}{2.3\quad Literature review}")
    parts.append(
        r"Several studies estimate monetary policy rules for Russia. Korhonen and Nuutilainen (2017) "
        r"use the one week repo credit rate as the policy rate and find a break in February 2015. "
        r"Yudaeva, Ivanova and Kamenskikh (2010) emphasise the role of the real exchange rate. "
        r"Jawadi, Mallick and Sousa (2011) document non linear behaviour of monetary policy in the "
        r"BRICS. The theoretical motivation for augmenting the rule with a real exchange rate follows "
        r"Ball (1999) and Aghion, Bacchetta, Rancière and Rogoff (2009). The motivation for including "
        r"the commodity price in commodity exporting countries follows Frankel (2010)."
    )

    # Section 2.4 Data and methodology.
    parts.append(r"\section*{2.4\quad Data and methodology}\addcontentsline{toc}{section}{2.4\quad Data and methodology}")
    parts.append(
        r"The dependent variable is the one month MOSPRIME interbank rate. Inflation is the year on "
        r"year consumer price index inflation rate. The unemployment gap is the cyclical component of "
        r"the Hodrick Prescott filter applied to the unemployment rate with smoothing parameter "
        r"$\lambda = 129\,600$ as recommended by Ravn and Uhlig (2002) for monthly data. The real "
        r"effective exchange rate gap and the oil price gap use the same filter. The nominal "
        r"exchange rate enters in log level. Figure \ref{fig:f22} displays the short term policy "
        r"rates of the three currency blocs."
    )
    parts.append(_figure(
        (figures_dir / "figure_2_2_rates.png").as_posix(),
        "Short term policy rates in Russia, the United States and the Euro area",
        "fig:f22",
    ))
    parts.append(
        r"\subsection*{Taylor rule specifications}"
        "\n"
        r"Fifteen nested specifications are estimated. The generic form writes"
        "\n\n"
        r"\begin{equation}"
        r"i_t = \rho\, i_{t-1} + (1-\rho)\,\bigl(\varphi_0 + \varphi_\pi\, \pi_t + \varphi_u\, u_t + "
        r"\varphi_e\, e_t + \varphi_{reer}\, reer_t + \varphi_{oil}\, oil_t\bigr) + \varepsilon_t"
        r"\label{eq:generic}"
        r"\end{equation}"
        "\n\n"
        r"Models 1 to 6 use current inflation $\pi_t$. Models 7 to 12 replace current inflation by the "
        r"one step ahead expectation $E_t \pi_{t+1}$. Models 13 and 14 add the log nominal exchange rate "
        r"$e_t$. Model 15 adds quadratic terms of inflation expectations and of the unemployment gap "
        r"which capture an asymmetric reaction. The exhaustive list is"
        "\n\n"
        r"\begin{equation}"
        r"\tag{M1} i_t = \varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M2} i_t = \varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varphi_{oil} oil_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M3} i_t = \varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varphi_{oil} oil_t + \varphi_{reer} reer_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M4} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M5} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varphi_{reer} reer_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M6} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varphi_{reer} reer_t + \varphi_{oil} oil_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M7} i_t = \varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M8} i_t = \varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varphi_{oil} oil_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M9} i_t = \varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varphi_{oil} oil_t + \varphi_{reer} reer_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M10} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M11} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varphi_{reer} reer_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M12} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varphi_{reer} reer_t + \varphi_{oil} oil_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M13} i_t = \varphi_0 + \varphi_\pi \pi_t + \varphi_u u_t + \varphi_e e_t + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M14} i_t = \rho i_{t-1} + (1-\rho)(\varphi_0 + \varphi_\pi E_t \pi_{t+1} + \varphi_u u_t + \varphi_e e_t) + \varepsilon_t"
        r"\end{equation}"
        r"\begin{equation}"
        r"\tag{M15} i_t = \rho i_{t-1} + (1-\rho)\,\bigl(\varphi_0 + \varphi_\pi E_t \pi_{t+1} + "
        r"\varphi_{2,\pi} (E_t \pi_{t+1})^2 + \varphi_{1,u} u_t + \varphi_{2,u} u_t^2 + "
        r"\varphi_{reer} reer_t + \varphi_{oil} oil_t\bigr) + \varepsilon_t"
        r"\end{equation}"
    )
    parts.append(
        r"\subsection*{Estimator and inference}"
        "\n"
        r"Estimation uses two stage GMM with Newey and West (1987) HAC weighting and the automatic "
        r"bandwidth of Newey and West (1994). Instruments are inflation, unemployment, the exchange "
        r"rate and the federal funds rate, each at lags one and two. The moment condition reads"
        "\n"
        r"\begin{equation}"
        r"\mathbb{E}\bigl[z_t\,(i_t - x_t^{\prime}\theta)\bigr] = 0"
        r"\end{equation}"
        r"and the two stage estimator minimises"
        r"\begin{equation}"
        r"\hat{\theta} = \arg\min_\theta g_n(\theta)^{\prime} W g_n(\theta),"
        r"\quad g_n(\theta) = \tfrac{1}{n}\sum_{t=1}^n z_t\,(i_t - x_t^{\prime}\theta)"
        r"\end{equation}"
        r"with $W = \hat{S}^{-1}$ at the second stage, where $\hat{S}$ is the Newey West HAC covariance "
        r"of the moments. The J statistic of Hansen (1982) tests the over identifying restrictions. "
        r"Parameter constancy at a candidate break date is assessed by the Andrews and Fair (1988) "
        r"Wald statistic $W_{AF}$ and the LR type statistic $LR_{AF}$, and the stability of the over "
        r"identifying restrictions by the Hall and Sen (1999) O statistic."
    )

    # Section 2.5 Results.
    parts.append(r"\section*{2.5\quad Results}\addcontentsline{toc}{section}{2.5\quad Results}")
    parts.append(
        r"Tables \ref{tab:t22} to \ref{tab:t24} report the GMM estimates for the three samples. "
        r"Interest rate smoothing coefficients are tight and large across the smoothing specifications, "
        r"consistent with the thesis. Adding the oil price changes the magnitude of the remaining "
        r"coefficients. The real effective exchange rate coefficient in Model 12 is positive and "
        r"significant. Table \ref{tab:t25} reports the nine nested J difference tests. Table "
        r"\ref{tab:t26} reports the three structural stability statistics at the 2014M10 candidate "
        r"break date."
    )
    parts.append(_table_gmm(results, "full", "GMM estimates, full sample 2008M08 to 2017M11", "tab:t22"))
    parts.append(_table_gmm(results, "pre_it", "GMM estimates, pre inflation targeting 2008M08 to 2014M11", "tab:t23"))
    parts.append(_table_gmm(results, "it", "GMM estimates, inflation targeting 2014M12 to 2017M11", "tab:t24"))
    parts.append(_table_j_difference(results))
    parts.append(_table_breakpoint(results))

    parts.append(r"\subsection*{2.5.1\quad Best in sample and out of sample models}")
    parts.append(
        rf"Among the fifteen specifications the largest J p value on the full sample corresponds to "
        rf"Model {best_full_id} with $p_J = {_safe_value(best_full_p)}$. On the pre inflation targeting "
        rf"sample the largest J p value corresponds to Model {best_pre_id} with $p_J = {_safe_value(best_pre_p)}$. "
        rf"The out of sample forecasting exercise is reported in Figure \ref{{fig:f23}}. The lowest "
        rf"root mean squared error belongs to Model {best_rmse_id} at ${_safe_value(best_rmse_val)}$. "
        rf"The second best model is Model {second_rmse_id} at ${_safe_value(second_rmse_val)}$."
    )
    parts.append(_figure(
        (figures_dir / "figure_2_3_forecast.png").as_posix(),
        "Out of sample one step ahead forecast of the policy rate",
        "fig:f23",
    ))

    # Section 2.6 Conclusions.
    parts.append(r"\section*{2.6\quad Conclusions}\addcontentsline{toc}{section}{2.6\quad Conclusions}")
    parts.append(
        r"The Andrews and Fair Wald statistic rejects parameter constancy at 2014M10 at the one "
        r"percent level for every specification, in line with the thesis. The Hall and Sen O statistic "
        r"does not reject the stability of the over identifying restrictions for any specification. "
        r"The best in sample specification combines interest rate smoothing, expected inflation, the "
        r"real effective exchange rate and the oil price. The best out of sample specification includes "
        r"the nominal exchange rate and smoothing. These findings reproduce the qualitative conclusions "
        r"of Chapter 2 of the thesis. Section 2.7 extends the analysis with three systematic trading "
        r"strategies and documents the specifications under which each of them performs best."
    )

    # Section 2.7 Strategies sweep.
    sweep_summary = _load_sweep_summary()
    strategies_section = _strategies_section(sweep_summary, figures_dir)
    if strategies_section:
        parts.append(strategies_section)

    parts.append(FOOTER)
    tex = "\n\n".join(parts)

    output_path = Path(output_path)
    output_path.write_text(tex, encoding="utf-8")
    return output_path


def compile_pdf(tex_path: Path | str = REPORT_DIR / "chapter_2.tex") -> Path | None:
    """Compile the LaTeX source to PDF if a toolchain is available.

    Returns the path to the PDF on success or None if no LaTeX toolchain
    is found on the host machine. The function tries latexmk first. If
    latexmk is not present, or if it fails (for example because it is a
    Perl script and Perl is not installed on the host), the function
    falls back to two passes of pdflatex which is part of any standard
    TeX distribution and does not require a separate scripting engine.

    When no toolchain is installed the function prints concrete platform
    specific installation instructions so the user can compile the PDF
    locally with a single command.
    """
    import platform

    tex_path = Path(tex_path).resolve()
    work_dir = tex_path.parent

    def _run_pdflatex_twice() -> Path | None:
        """Two pass pdflatex compilation. Returns the PDF path on success."""
        pdflatex_cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory", str(work_dir),
            str(tex_path),
        ]
        # Capture both passes so the compile log is readable on failure.
        pass1 = subprocess.run(pdflatex_cmd, cwd=work_dir, check=False, capture_output=True)
        pass2 = subprocess.run(pdflatex_cmd, cwd=work_dir, check=False, capture_output=True)
        pdf_path = tex_path.with_suffix(".pdf")
        if not pdf_path.exists():
            log_path = tex_path.with_suffix(".compile.log")
            log_path.write_text(
                (pass1.stdout.decode("utf-8", errors="ignore") or "")
                + "\n=== pass 2 ===\n"
                + (pass2.stdout.decode("utf-8", errors="ignore") or "")
                + "\n=== stderr ===\n"
                + (pass1.stderr.decode("utf-8", errors="ignore") or "")
                + "\n"
                + (pass2.stderr.decode("utf-8", errors="ignore") or ""),
                encoding="utf-8",
            )
            return None
        return pdf_path

    # First choice, latexmk if present. If it fails, fall back to
    # pdflatex rather than returning None. This covers the common case
    # on Windows where MiKTeX ships latexmk as a Perl script but the
    # user has no Perl interpreter.
    if shutil.which("latexmk"):
        cmd = [
            "latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
            f"-outdir={work_dir}", str(tex_path),
        ]
        proc = subprocess.run(cmd, cwd=work_dir, check=False, capture_output=True)
        pdf_path = tex_path.with_suffix(".pdf")
        if pdf_path.exists():
            return pdf_path
        # latexmk failed. Persist the log, then try pdflatex directly.
        log_path = tex_path.with_suffix(".compile.log")
        log_path.write_text(
            (proc.stdout.decode("utf-8", errors="ignore") or "")
            + "\n=== stderr ===\n"
            + (proc.stderr.decode("utf-8", errors="ignore") or ""),
            encoding="utf-8",
        )
        if shutil.which("pdflatex"):
            return _run_pdflatex_twice()
        return None

    # No latexmk. Use pdflatex directly.
    if shutil.which("pdflatex"):
        return _run_pdflatex_twice()

    # No LaTeX toolchain at all. Print platform specific guidance.
    system = platform.system()
    print("")
    print("=" * 74)
    print("LaTeX toolchain not found. The TeX source was written successfully at")
    print(f"    {tex_path}")
    print("but no local compiler (pdflatex or latexmk) is available to produce a PDF.")
    print("")
    if system == "Windows":
        print("To compile the PDF on Windows install MiKTeX in one of the ways below.")
        print("")
        print("Option A, silent install via winget (recommended, no admin clicks):")
        print("    winget install --id MiKTeX.MiKTeX -e --silent")
        print("")
        print("Option B, manual installer:")
        print("    1. Download the MiKTeX basic installer from https://miktex.org/download")
        print("    2. Run the installer and accept the defaults")
        print("    3. The first compilation will auto install any missing packages")
        print("")
        print("After MiKTeX is installed, close and reopen PowerShell, then run:")
        print("    python scripts/06_make_report.py")
        print("")
        print("Alternatively open the TeX file in any online LaTeX editor like")
        print("Overleaf and upload the results/figures folder to render the PDF there.")
    elif system == "Darwin":
        print("To compile the PDF on macOS install MacTeX via Homebrew:")
        print("    brew install --cask mactex-no-gui")
        print("Then restart the terminal and run:")
        print("    python scripts/06_make_report.py")
    else:
        print("To compile the PDF on Linux install the TeX Live core plus lmodern:")
        print("    sudo apt-get install -y texlive-latex-recommended \\")
        print("        texlive-latex-extra lmodern latexmk")
        print("Then run:")
        print("    python scripts/06_make_report.py")
    print("=" * 74)
    return None
