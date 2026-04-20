"""Out of sample forecasting engine.

The engine performs one step ahead forecasts by re estimating the model
at every date of the forecast horizon. The estimation window grows by
one observation at each step. The forecast uses the latest values of the
regressors that are known at the time of the forecast.

The exercise reproduces Figure 2.3 of the thesis where Models 1, 13 and
14 are estimated on the sub sample that ends at November 2014 and then
forecast the policy rate from December 2014 to November 2017.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import Config
from ..utils.logging import get_logger
from ..utils.progress import progress
from ..models.estimate import build_inputs
from .gmm import estimate_gmm
from ..models.registry import get

logger = get_logger(__name__)


@dataclass
class ForecastResult:
    """Container with the forecast path and the prediction errors."""

    model_id: int
    predictions: pd.Series
    actual: pd.Series
    errors: pd.Series
    rmse: float
    mae: float


def rolling_forecast(
    panel: pd.DataFrame,
    model_id: int,
    config: Config,
    in_sample_end: str,
    horizon_end: str,
) -> ForecastResult:
    """Compute one step ahead forecasts for one specification.

    The in sample window starts at the first date of the full sample and
    ends at `in_sample_end`. At each step of the horizon the window is
    extended by one month, the model is re estimated, and the policy
    rate forecast is produced from the regressors observed at the new
    step. This emulates a real time exercise without look ahead bias.
    """
    spec = get(model_id)
    interest_rate_code = config.variables.interest_rate
    start = config.samples["full"].start
    horizon_dates = pd.date_range(
        start=pd.to_datetime(in_sample_end) + pd.offsets.MonthEnd(1),
        end=pd.to_datetime(horizon_end) + pd.offsets.MonthEnd(0),
        freq="ME",
    )

    predictions: Dict[pd.Timestamp, float] = {}
    for forecast_date in progress(horizon_dates, description=f"Forecast Model {model_id}"):
        prev_month_end = forecast_date - pd.offsets.MonthEnd(1)
        window_end = prev_month_end.strftime("%Y-%m")
        try:
            inputs = build_inputs(panel, spec, config, start, window_end)
            if inputs.x.shape[0] < inputs.x.shape[1] + 2:
                continue
            result = estimate_gmm(inputs.y, inputs.x, inputs.z)
        except Exception as exc:
            logger.warning("Forecast step %s failed. %s", forecast_date.date(), exc)
            continue

        # Build the regressor row for the forecast date.
        row = _build_forecast_row(panel, spec, config, forecast_date)
        if row is None:
            continue
        prediction = float(np.dot(row, result.coefficients))
        predictions[forecast_date] = prediction

    pred_series = pd.Series(predictions, name=f"FCST_MODEL_{model_id}").sort_index()
    actual = panel[interest_rate_code].loc[pred_series.index]
    errors = actual - pred_series
    rmse = float(np.sqrt(np.nanmean(errors ** 2))) if not errors.empty else float("nan")
    mae = float(np.nanmean(np.abs(errors))) if not errors.empty else float("nan")
    return ForecastResult(
        model_id=model_id,
        predictions=pred_series,
        actual=actual,
        errors=errors,
        rmse=rmse,
        mae=mae,
    )


def _build_forecast_row(
    panel: pd.DataFrame,
    spec,
    config: Config,
    forecast_date: pd.Timestamp,
) -> np.ndarray | None:
    """Return the vector of regressors observed at the forecast date."""
    interest_rate_code = config.variables.interest_rate
    df = panel.copy()
    df["const"] = 1.0
    if spec.has_smoothing:
        df[f"{interest_rate_code}_LAG1"] = df[interest_rate_code].shift(1)
    for q in spec.quadratic_terms:
        df[f"{q}_SQ"] = df[q] ** 2

    try:
        row = df.loc[forecast_date]
    except KeyError:
        return None
    cols = spec.full_regressor_list(interest_rate_code)
    values = row[cols].values.astype(np.float64)
    if np.any(np.isnan(values)):
        return None
    return values
