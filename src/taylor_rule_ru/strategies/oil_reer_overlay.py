"""Strategy two. Oil conditional real exchange rate overlay.

Rationale
---------
Frankel (2010) shows that the central banks of commodity exporting
countries react to the commodity price in their policy rule. Ferraro,
Rogoff and Rossi (2015) document that the contemporaneous oil price
forecasts the exchange rates of commodity exporters at monthly
frequency. Kilian and Zhou (2022) refine the link with an oil demand
decomposition and a volatility control.

Design
------
The strategy uses Model twelve to recover the long run relationship
between the policy rate, the real effective exchange rate and the oil
price. At each date the strategy computes the deviation of the observed
real effective rate from the level implied by the rule at the observed
oil price and at the observed policy rate. When the deviation breaches
an upper threshold the ruble is overvalued relative to the model. The
strategy goes short the ruble against a funding basket. When the
deviation breaches a lower threshold the strategy takes the opposite
side.

The strategy is volatility targeted. The gross notional is scaled such
that the ex ante annualised volatility of the position equals the
target set in the configuration.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..econometrics.gmm import estimate_gmm
from ..models.estimate import build_inputs
from ..models.registry import get
from ..utils.logging import get_logger
from .base import Strategy

logger = get_logger(__name__)


class OilREERCarry(Strategy):
    """Oil conditional REER deviation strategy for commodity FX."""

    name: str = "oil_reer_overlay"

    def __init__(
        self,
        config: Config | None = None,
        base_model: int = 12,
        upper_threshold: float = 2.0,
        lower_threshold: float = -2.0,
        volatility_target: float = 0.10,
        holding_period_months: int = 1,
        transaction_cost_bps: float = 5.0,
        **extra,
    ) -> None:
        super().__init__()
        self.config = config or load_config()
        self.base_model = int(base_model)
        self.upper_threshold = float(upper_threshold)
        self.lower_threshold = float(lower_threshold)
        self.volatility_target = float(volatility_target)
        self.holding_period_months = int(holding_period_months)
        self.transaction_cost = float(transaction_cost_bps) / 10000.0
        self.extra_params = dict(extra)

    def prepare_signals(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with two columns, `deviation` and `z_score`.

        The deviation is the difference in percentage points between the
        observed real effective rate and the level implied by the rule
        at the observed oil price and policy rate. The z score is the
        deviation standardised by its rolling volatility over a two year
        window.
        """
        spec = get(self.base_model)
        window = self.config.samples["full"]
        inputs = build_inputs(panel, spec, self.config, window.start, window.end)
        result = estimate_gmm(inputs.y, inputs.x, inputs.z)

        # Recover the long run coefficients. Under smoothing the long
        # run coefficient of a regressor equals its short run coefficient
        # divided by one minus the smoothing coefficient.
        interest_rate_code = self.config.variables.interest_rate
        names = inputs.regressor_names
        theta = result.coefficients
        rho_index = names.index(f"{interest_rate_code}_LAG1") if spec.has_smoothing else None
        rho = theta[rho_index] if rho_index is not None else 0.0
        denom = max(1.0 - rho, 1.0e-6)

        def long_run(code: str) -> float:
            if code in names:
                return theta[names.index(code)] / denom
            return 0.0

        const_idx = names.index("const")
        const_lr = theta[const_idx] / denom
        beta_inflation = long_run("CPI_YOY_EXP_1M")
        beta_unemp = long_run("UNEMP_HP_GAP")
        beta_reer = long_run("REER_GAP")
        beta_oil = long_run("BRENT_GAP")

        # The implied REER at the observed policy rate and oil price.
        # Solving the rule for REER_GAP yields an implied REER gap.
        if np.isclose(beta_reer, 0.0):
            implied_reer_gap = pd.Series(index=panel.index, dtype=float)
        else:
            implied_reer_gap = (
                panel[interest_rate_code]
                - const_lr
                - beta_inflation * panel["CPI_YOY_EXP_1M"]
                - beta_unemp * panel["UNEMP_HP_GAP"]
                - beta_oil * panel["BRENT_GAP"]
            ) / beta_reer

        deviation = panel["REER_GAP"] - implied_reer_gap
        rolling_vol = deviation.rolling(window=24, min_periods=12).std(ddof=1)
        z_score = deviation / rolling_vol
        return pd.concat([deviation.rename("deviation"), z_score.rename("z_score")], axis=1)

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        """Return positions on the commodity currency.

        A positive deviation means that the ruble is stronger than the
        rule implied level. The strategy goes short the ruble, that is
        it goes long USDRUB. The position is held for the configured
        number of months and then rebuilt.
        """
        z = signals["z_score"]
        raw = np.where(z > self.upper_threshold, 1.0, np.where(z < self.lower_threshold, -1.0, 0.0))
        raw_series = pd.Series(raw, index=signals.index, name="raw_position")
        # Ex ante volatility scaling with a backward looking standard
        # deviation of monthly log FX returns over twelve months.
        return raw_series.to_frame()

    def realise_returns(self, positions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
        """Return monthly P and L of a long position in USDRUB.

        A long in USDRUB corresponds to a short position in the ruble.
        The sign convention in `generate_positions` is therefore
        aligned with the sign of the USDRUB return.
        """
        fx_return = (
            np.log(panel["USDRUB"]).diff().rename("fx_return")
        )
        # Volatility target the position.
        trailing_vol = fx_return.rolling(window=12, min_periods=6).std(ddof=1) * np.sqrt(12)
        scale = (self.volatility_target / trailing_vol).replace([np.inf, -np.inf], np.nan).clip(upper=5.0)
        lagged_pos = positions["raw_position"].shift(1).reindex(fx_return.index)
        pnl = lagged_pos * scale.shift(1).reindex(fx_return.index) * fx_return
        turnover = positions["raw_position"].diff().abs().reindex(pnl.index)
        cost = turnover * self.transaction_cost
        return (pnl - cost.fillna(0.0)).rename("returns")
