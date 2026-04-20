"""Writers of Tables 2.2 to 2.6.

Each writer takes the dictionary of GMMResult objects returned by the
estimation driver and writes one CSV file per table under
`results/tables/`. A helper also writes a Markdown version next to the
CSV for readability.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..econometrics.gmm import GMMResult
from ..econometrics.tests import j_difference_test, andrews_fair_breakpoint
from ..models.registry import get, SPECIFICATIONS

TABLE_DIR = Path("results/tables")


def _ensure_dir() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def _write_markdown(df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Write a DataFrame as a GitHub flavoured Markdown table with a title."""
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(str(c) for c in df.columns) + " |")
    lines.append("|" + "|".join([" --- "] * len(df.columns)) + "|")
    for _, row in df.iterrows():
        cells = [str(v) if v is not None and not pd.isna(v) else "" for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Notes. Standard errors in parentheses. Stars mark 10, 5 and 1 percent significance levels.")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _pretty_cell(value: float, se: float, p_value: float) -> str:
    """Return a cell of the form `value*** (se)` with significance stars."""
    if np.isnan(value):
        return ""
    stars = ""
    if p_value < 0.01:
        stars = "***"
    elif p_value < 0.05:
        stars = "**"
    elif p_value < 0.1:
        stars = "*"
    return f"{value:.3f}{stars} ({se:.3f})"


def write_estimate_table(
    results: Dict[Tuple[int, str], GMMResult],
    sample_name: str,
    file_suffix: str,
) -> Path:
    """Write the GMM estimate table for one sample.

    The columns follow the layout of Tables 2.2 to 2.4 in the thesis.
    """
    _ensure_dir()
    columns = [
        "I_LAG1",
        "CPI_YOY",
        "CPI_YOY_EXP_1M",
        "UNEMP_HP_GAP",
        "USDRUB_LOG",
        "REER_GAP",
        "BRENT_GAP",
        "const",
    ]
    display_columns = {
        "I_LAG1": "I(-1)",
        "CPI_YOY": "INFL",
        "CPI_YOY_EXP_1M": "INFL(1)",
        "UNEMP_HP_GAP": "UNEMPL",
        "USDRUB_LOG": "EXCH",
        "REER_GAP": "REAL EXCH",
        "BRENT_GAP": "OIL",
        "const": "C",
    }
    rows = []
    for model_id in sorted(SPECIFICATIONS.keys()):
        key = (model_id, sample_name)
        if key not in results:
            continue
        res = results[key]
        row = {"Model": f"Model {model_id}"}
        name_to_index = {n: i for i, n in enumerate(res.regressor_names)}
        interest_rate_lag = None
        for name in name_to_index:
            if name.endswith("_LAG1") and not name.startswith(("CPI", "UNEMP", "USDRUB", "FEDFUNDS", "REER", "BRENT", "EURIBOR")):
                interest_rate_lag = name
        for code in columns:
            target = interest_rate_lag if code == "I_LAG1" else code
            if target is None or target not in name_to_index:
                row[display_columns[code]] = ""
                continue
            idx = name_to_index[target]
            row[display_columns[code]] = _pretty_cell(
                res.coefficients[idx],
                res.standard_errors[idx],
                res.p_values[idx],
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = TABLE_DIR / f"table_2_{file_suffix}.csv"
    df.to_csv(out_path, index=False)
    _write_markdown(df, TABLE_DIR / f"table_2_{file_suffix}.md",
                    title=f"Table 2.{file_suffix}. GMM estimates of the Taylor rule")
    return out_path


def write_j_difference_table(
    results: Dict[Tuple[int, str], GMMResult],
    nested_pairs: list[tuple[int, int, list[str]]],
) -> Path:
    """Write Table 2.5 with the J difference tests across nested pairs.

    Parameters
    ----------
    nested_pairs : list of tuples
        Each item is `(restricted_model_id, unrestricted_model_id, added_variables)`.
    """
    _ensure_dir()
    rows = []
    for restricted_id, unrestricted_id, added in nested_pairs:
        row = {
            "Pair": f"Model {restricted_id} vs Model {unrestricted_id}",
            "Added": ", ".join(added),
        }
        for sample_name in ("pre_it", "full"):
            if (restricted_id, sample_name) in results and (unrestricted_id, sample_name) in results:
                _, p_value, _ = j_difference_test(
                    results[(restricted_id, sample_name)],
                    results[(unrestricted_id, sample_name)],
                )
                row[f"p_value_{sample_name}"] = f"{p_value:.3f}" if not np.isnan(p_value) else ""
            else:
                row[f"p_value_{sample_name}"] = ""
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = TABLE_DIR / "table_2_5.csv"
    df.to_csv(out_path, index=False)
    return out_path


def write_breakpoint_table(
    full_results: Dict[int, GMMResult],
    before_results: Dict[int, GMMResult],
    after_results: Dict[int, GMMResult],
) -> Path:
    """Write Table 2.6 with the J statistic and the three breakpoint tests."""
    _ensure_dir()
    rows = []
    for model_id in sorted(SPECIFICATIONS.keys()):
        if model_id not in full_results:
            continue
        full_res = full_results[model_id]
        row: dict[str, object] = {"Model": f"Model {model_id}"}
        row["Prob(J-statistic)"] = f"{full_res.j_p_value:.4f}" if not np.isnan(full_res.j_p_value) else ""
        if model_id in before_results and model_id in after_results:
            tests = andrews_fair_breakpoint(full_res, before_results[model_id], after_results[model_id])
            row["Andrews-Fair Wald p"] = f"{tests.wald_p_value:.4f}"
            row["Andrews-Fair LR p"] = f"{tests.lr_p_value:.4f}"
            row["Hall-Sen O p"] = (
                f"{tests.o_p_value:.4f}" if not np.isnan(tests.o_p_value) else ""
            )
        else:
            row["Andrews-Fair Wald p"] = ""
            row["Andrews-Fair LR p"] = ""
            row["Hall-Sen O p"] = ""
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = TABLE_DIR / "table_2_6.csv"
    df.to_csv(out_path, index=False)
    return out_path
