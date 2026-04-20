"""Strategy one. Taylor rule residual rates carry.

Rationale
---------
Molodtsova and Papell (2009) show that the residual of a Taylor rule
has out of sample predictive power for exchange rates at monthly
frequency. Engel and West (2006) explain the mechanism through the
present value representation of asset prices. The current strategy
applies the same logic to rates. Countries whose observed policy rate
is below the rule implied rate have a positive expected hike and
therefore a negative expected bond return. Countries whose observed
rate is above the rule implied rate have the opposite outlook.

Design
------
The strategy estimates Model twelve on a rolling window for every
country in the cross section. At each rebalance date the strategy ranks
countries by the residual. It goes long the bond total return index of
the bottom quantile and short the bond total return index of the top
quantile. The implementation takes the leverage and the transaction
cost from the strategy configuration.

This single file implementation runs on the Russian panel only. The
cross sectional extension requires a panel of the same nine countries
and is left as a thin wrapper that loops over country specific panels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..models.estimate import build_inputs
from ..econometrics.gmm import estimate_gmm
from ..models.registry import get
from ..utils.logging import get_logger
from ..utils.progress import progress
from .base import Strategy

logger = get_logger(__name__)


@dataclass
class CountryResidual:
    """Fitted and observed rates for one country on a given date."""

    date: pd.Timestamp
    country: str
    observed_rate: float
    fitted_rate: float
    residual: float


class TaylorRuleResidualCarry(Strategy):
    """Cross sectional rates carry on the Taylor rule residual."""

    name: str = "rate_residual_carry"

    def __init__(
        self,
        config: Config | None = None,
        estimation_window_months: int = 60,
        rebalance_frequency: str = "monthly",
        quantile_top: float = 0.2,
        quantile_bottom: float = 0.2,
        leverage: float = 1.0,
        transaction_cost_bps: float = 3.0,
        model_id: int = 12,
        **extra,
    ) -> None:
        super().__init__()
        self.config = config or load_config()
        self.estimation_window_months = int(estimation_window_months)
        self.rebalance_frequency = rebalance_frequency
        self.quantile_top = float(quantile_top)
        self.quantile_bottom = float(quantile_bottom)
        self.leverage = float(leverage)
        self.transaction_cost = float(transaction_cost_bps) / 10000.0
        self.model_id = int(model_id)
        self.extra_params = dict(extra)

    def prepare_signals(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Compute the rolling Taylor rule residual for the single country panel.

        For multi country panels the wrapper `compute_residual_panel`
        repeats this call for every country and concatenates the output.
        """
        spec = get(self.model_id)
        interest_rate_code = self.config.variables.interest_rate
        start = panel.index.min().strftime("%Y-%m")
        residuals: dict[pd.Timestamp, float] = {}

        dates = panel.index[self.estimation_window_months :]
        for date in progress(dates, description="Residual estimation"):
            window_end_dt = date - pd.offsets.MonthEnd(1)
            window_end = window_end_dt.strftime("%Y-%m")
            try:
                inputs = build_inputs(panel, spec, self.config, start, window_end)
                if inputs.x.shape[0] < inputs.x.shape[1] + 2:
                    continue
                result = estimate_gmm(inputs.y, inputs.x, inputs.z)
            except Exception as exc:
                logger.debug("Residual estimation failed on %s. %s", date.date(), exc)
                continue

            row = self._row(panel, spec, date)
            if row is None:
                continue
            fitted = float(np.dot(row, result.coefficients))
            observed = float(panel[interest_rate_code].loc[date])
            if np.isnan(observed):
                continue
            residuals[date] = observed - fitted

        signal = pd.Series(residuals, name="residual").sort_index().to_frame()
        return signal

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        """Map the residual into a risk managed position on the local rate.

        The raw signal is the rolling z score of the residual computed
        over a twenty four month window. The position is non zero only
        when the absolute z score exceeds a threshold. This reduces
        trading in noise and concentrates risk on meaningful deviations.

        The P and L convention is that a cut in the rate is a positive
        return for a receiver position. Hence the position takes the
        same sign as the residual.
        """
        residual = signals["residual"]
        rolling_std = residual.rolling(window=24, min_periods=12).std()
        z_score = residual / rolling_std
        # Only trade when the absolute z score exceeds one.
        threshold = 1.0
        raw = np.where(z_score > threshold, 1.0, np.where(z_score < -threshold, -1.0, 0.0))
        positions = pd.Series(raw, index=residual.index, name="position") * self.leverage
        return positions.to_frame()

    def realise_returns(self, positions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
        """Return the monthly P and L proxy.

        The proxy approximates the P and L of a constant duration receiver
        by minus the monthly change in the policy rate. Transaction costs
        are applied on the change of the position.
        """
        interest_rate_code = self.config.variables.interest_rate
        rate_change = panel[interest_rate_code].diff().reindex(positions.index)
        pnl = -positions["position"].shift(1) * rate_change / 100.0
        turnover = positions["position"].diff().abs()
        cost = turnover * self.transaction_cost
        return (pnl - cost.reindex(pnl.index).fillna(0.0)).rename("returns")

    def _row(self, panel: pd.DataFrame, spec, date: pd.Timestamp) -> np.ndarray | None:
        """Return the vector of regressors observed at the given date."""
        interest_rate_code = self.config.variables.interest_rate
        df = panel.copy()
        df["const"] = 1.0
        if spec.has_smoothing:
            df[f"{interest_rate_code}_LAG1"] = df[interest_rate_code].shift(1)
        for q in spec.quadratic_terms:
            df[f"{q}_SQ"] = df[q] ** 2
        if date not in df.index:
            return None
        cols = spec.full_regressor_list(interest_rate_code)
        values = df.loc[date, cols].values.astype(np.float64)
        if np.any(np.isnan(values)):
            return None
        return values


def compute_residual_panel(
    country_panels: dict[str, pd.DataFrame],
    config: Config | None = None,
    estimation_window_months: int = 60,
    model_id: int = 12,
) -> pd.DataFrame:
    """Return a wide DataFrame of residuals indexed by date across countries.

    The wrapper runs the single country signal computation once per
    country and stacks the result. The output feeds a cross sectional
    ranking in a live trading system.
    """
    strategy_template = TaylorRuleResidualCarry(
        config=config,
        estimation_window_months=estimation_window_months,
        model_id=model_id,
    )
    columns: List[pd.Series] = []
    for country, panel in country_panels.items():
        signals = strategy_template.prepare_signals(panel)
        columns.append(signals["residual"].rename(country))
    return pd.concat(columns, axis=1).sort_index()
