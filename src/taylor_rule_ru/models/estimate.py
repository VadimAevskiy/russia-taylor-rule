"""Driver that estimates every specification on every sample.

The driver assembles the regressor and instrument matrices for a given
sample and specification, calls the GMM estimator, and stores the
result. Estimation across specifications and samples runs in parallel
with joblib. A tqdm progress bar reports time estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..config import Config
from ..econometrics.gmm import GMMResult, estimate_gmm
from ..utils.logging import get_logger
from ..utils.progress import manual_progress
from .registry import Specification, SPECIFICATIONS, get

logger = get_logger(__name__)


@dataclass
class EstimationInput:
    """Regressor and instrument matrices plus the dependent vector."""

    y: np.ndarray
    x: np.ndarray
    z: np.ndarray
    regressor_names: List[str]
    instrument_names: List[str]
    index: pd.DatetimeIndex


def build_inputs(
    panel: pd.DataFrame,
    spec: Specification,
    config: Config,
    sample_start: str,
    sample_end: str,
) -> EstimationInput:
    """Assemble the matrices needed by `estimate_gmm`.

    Parameters
    ----------
    panel : DataFrame
        Cleaned monthly panel with the derived columns.
    spec : Specification
        Model specification.
    config : Config
        Validated configuration object.
    sample_start, sample_end : str
        Sample bounds in YYYY-MM format.
    """
    interest_rate_code = config.variables.interest_rate
    df = panel.loc[sample_start:sample_end].copy()

    # Add the lagged interest rate when smoothing is present.
    if spec.has_smoothing:
        df[f"{interest_rate_code}_LAG1"] = df[interest_rate_code].shift(1)

    # Build quadratic terms when requested by the specification.
    for q in spec.quadratic_terms:
        df[f"{q}_SQ"] = df[q] ** 2

    regressor_codes = spec.full_regressor_list(interest_rate_code)
    # Replace the constant placeholder with a column of ones.
    df["const"] = 1.0

    # Build the instrument matrix. The instruments are the listed series
    # at the specified lags plus a constant. The lagged interest rate, if
    # used as a regressor, is instrumented by its own lag.
    instrument_codes: List[str] = ["const"]
    for code in config.instruments.series:
        for lag in config.instruments.lags:
            col = f"{code}_LAG{lag}"
            df[col] = df[code].shift(lag)
            instrument_codes.append(col)
    if spec.has_smoothing:
        # The lag of the dependent variable needs its own instrument.
        col = f"{interest_rate_code}_LAG2"
        df[col] = df[interest_rate_code].shift(2)
        instrument_codes.append(col)

    # Drop observations with missing values on either side.
    required = set(regressor_codes) | set(instrument_codes) | {interest_rate_code}
    df = df.dropna(subset=list(required))

    y = df[interest_rate_code].values.astype(np.float64)
    x = df[regressor_codes].values.astype(np.float64)
    z = df[instrument_codes].values.astype(np.float64)
    return EstimationInput(
        y=y,
        x=x,
        z=z,
        regressor_names=regressor_codes,
        instrument_names=instrument_codes,
        index=df.index,
    )


def estimate_one(
    panel: pd.DataFrame, model_id: int, config: Config, sample_name: str
) -> Tuple[Tuple[int, str], GMMResult]:
    """Estimate one specification on one sample and return the result."""
    spec = get(model_id)
    window = config.samples[sample_name]
    inputs = build_inputs(panel, spec, config, window.start, window.end)
    result = estimate_gmm(
        inputs.y,
        inputs.x,
        inputs.z,
        regressor_names=inputs.regressor_names,
        instrument_names=inputs.instrument_names,
    )
    return (model_id, sample_name), result


def estimate_all(
    panel: pd.DataFrame,
    config: Config,
    model_ids: Optional[List[int]] = None,
    sample_names: Optional[List[str]] = None,
    n_jobs: int = -1,
) -> Dict[Tuple[int, str], GMMResult]:
    """Estimate the grid of specifications and samples in parallel.

    Parameters
    ----------
    panel : DataFrame
        Cleaned panel with the derived columns.
    config : Config
        Validated configuration object.
    model_ids : list of int, optional
        Identifiers to estimate. Defaults to every registered model.
    sample_names : list of str, optional
        Names of the samples. Defaults to every sample in the config.
    n_jobs : int
        Number of parallel workers. The default uses every physical core.
    """
    if model_ids is None:
        model_ids = list(SPECIFICATIONS.keys())
    if sample_names is None:
        sample_names = list(config.samples.keys())

    tasks = [(m, s) for m in model_ids for s in sample_names]
    results: Dict[Tuple[int, str], GMMResult] = {}

    logger.info(
        "Estimating %d specifications across %d samples with %d jobs",
        len(model_ids),
        len(sample_names),
        n_jobs,
    )

    with manual_progress("Estimating GMM", total=len(tasks)) as bar:
        def run(model_id: int, sample_name: str):
            out = estimate_one(panel, model_id, config, sample_name)
            return out

        batch_size = max(1, len(tasks) // 4)
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            batch_results = Parallel(n_jobs=n_jobs, backend="loky", prefer="processes")(
                delayed(run)(m, s) for m, s in batch
            )
            for key, res in batch_results:
                results[key] = res
                bar.update(1)
    return results
