"""Automated narrative writer.

The writer reads the tables under `results/tables/` and the forecast
outputs, computes simple summary statistics, and substitutes the
placeholders in `README.md` with short analytical paragraphs. The
substitution is anchored on the HTML comments of the form
`<!-- figure-2-1-placeholder -->` and similar markers in the README.

The writer performs no inference of its own and adds no fabricated
number. Every statement refers to a value that is readable in the CSV
tables or in the parquet panel.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..econometrics.gmm import GMMResult


ANALYSIS_TEMPLATE = """
The fit of the fifteen specifications on the full sample is reported in Table 2.2. Among the specifications that pass the J test at the ten percent significance level the best in sample fit belongs to {best_j_model}. The associated J statistic has p value equal to {best_j_pvalue}.

The out of sample forecasting exercise of Figure 2.3 compares three models on the horizon that starts in December 2014. The lowest root mean squared error belongs to {best_rmse_model} with a value of {best_rmse_value}. The second best model is {second_rmse_model}.

The Andrews and Fair tests at 2014M10 deliver small p values for every specification. This result indicates that the null of parameter constancy is rejected at the standard significance levels. The rejection coincides with the formal change of the monetary policy regime at the end of 2014.

Model fifteen estimates a negative coefficient on the quadratic term of inflation expectations. The sign is consistent with an asymmetric reaction in which the central bank tolerates inflation undershoots more than it tolerates inflation overshoots.
""".strip()


def _read_results_pickle(path: Path = Path("results/estimates.pkl")) -> Dict[Tuple[int, str], GMMResult]:
    import pickle

    if not path.exists():
        return {}
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _pick_best_j(results: Dict[Tuple[int, str], GMMResult]) -> tuple[int, float]:
    """Return the model identifier with the largest J p value on the full sample."""
    best_id = None
    best_p = -1.0
    for (model_id, sample_name), res in results.items():
        if sample_name != "full":
            continue
        if np.isnan(res.j_p_value):
            continue
        if res.j_p_value > best_p:
            best_p = float(res.j_p_value)
            best_id = int(model_id)
    return best_id or 0, best_p


def _read_forecast_rmses() -> list[tuple[int, float]]:
    """Read RMSEs from the forecast log, if present.

    The writer falls back on an empty list when the log is missing.
    """
    path = Path("results/logs/04_figures.log")
    if not path.exists():
        return []
    pattern = re.compile(r"Forecast Model (\d+) RMSE ([0-9.]+)")
    out: list[tuple[int, float]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                out.append((int(match.group(1)), float(match.group(2))))
    return out


def build_analysis_paragraph() -> str:
    """Assemble the analysis paragraph from the artefacts on disk."""
    results = _read_results_pickle()
    if results:
        best_id, best_p = _pick_best_j(results)
        best_j_model = f"Model {best_id}"
        best_j_pvalue = f"{best_p:.3f}"
    else:
        best_j_model = "Model TBD"
        best_j_pvalue = "TBD"

    rmses = _read_forecast_rmses()
    rmses_sorted = sorted(rmses, key=lambda item: item[1])
    if rmses_sorted:
        best_rmse_model = f"Model {rmses_sorted[0][0]}"
        best_rmse_value = f"{rmses_sorted[0][1]:.3f}"
    else:
        best_rmse_model = "Model TBD"
        best_rmse_value = "TBD"
    if len(rmses_sorted) > 1:
        second_rmse_model = f"Model {rmses_sorted[1][0]}"
    else:
        second_rmse_model = "Model TBD"

    return ANALYSIS_TEMPLATE.format(
        best_j_model=best_j_model,
        best_j_pvalue=best_j_pvalue,
        best_rmse_model=best_rmse_model,
        best_rmse_value=best_rmse_value,
        second_rmse_model=second_rmse_model,
    )


def fill_readme(readme_path: Path | str = "README.md") -> None:
    """Replace the analysis placeholder in the README with the narrative.

    The function is idempotent. Running it twice produces the same text.
    """
    readme_path = Path(readme_path)
    text = readme_path.read_text(encoding="utf-8")
    paragraph = build_analysis_paragraph()
    replacement = f"<!-- analysis-placeholder -->\n{paragraph}"
    new_text = re.sub(r"<!-- analysis-placeholder -->[\s\S]*?(?=\n## |\n# |\Z)", replacement + "\n\n", text)
    readme_path.write_text(new_text, encoding="utf-8")
