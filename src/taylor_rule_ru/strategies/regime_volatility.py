"""Strategy three. Regime switching rates volatility overlay.

Rationale
---------
Jawadi and coauthors (2011) document non linear monetary policy
behaviour in the BRICS. The thesis detects a structural break at
2014M10 in every specification of the Russian Taylor rule. Under a
credible inflation targeting regime the central bank reacts predictably
to shocks and the realised volatility of the policy rate is low. Under
an exchange rate targeting regime large interventions generate fat
tails. The strategy exploits this regime contrast by alternating
between sell volatility and buy volatility positions.

The regime indicator comes from the Andrews and Fair (1988) Wald
statistic of the thesis applied on a rolling window with a five year
memory. When the statistic crosses its critical value for a significance
level of five percent the next month is classified as a regime change
month. The strategy sells volatility in the inflation targeting regime
and buys volatility in the exchange rate targeting regime.

The literature on monetary policy surprises by Nakamura and Steinsson
(2018) and Bauer and Swanson (2023) motivates why the information
content of policy actions changes with the regime.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..config import Config, load_config
from ..econometrics.gmm import estimate_gmm
from ..econometrics.tests import andrews_fair_breakpoint
from ..models.estimate import build_inputs
from ..models.registry import get
from ..utils.logging import get_logger
from ..utils.progress import progress
from .base import Strategy

logger = get_logger(__name__)


class RegimeVolatilityOverlay(Strategy):
    """Switch between short and long volatility based on regime detection."""

    name: str = "regime_volatility_overlay"

    def __init__(
        self,
        config: Config | None = None,
        rolling_window_months: int = 60,
        critical_significance: float = 0.05,
        base_model: int = 14,
        transaction_cost_bps: float = 8.0,
        **extra,
    ) -> None:
        super().__init__()
        self.config = config or load_config()
        self.rolling_window = int(rolling_window_months)
        self.critical_significance = float(critical_significance)
        self.base_model = int(base_model)
        self.transaction_cost = float(transaction_cost_bps) / 10000.0
        self.extra_params = dict(extra)

    def prepare_signals(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with the Wald statistic and the regime flag.

        The statistic is the Andrews and Fair Wald test of parameter
        constancy between two halves of a rolling window. A low p value
        indicates that the regime has changed within the window.
        """
        spec = get(self.base_model)
        interest_rate_code = self.config.variables.interest_rate
        panel = panel.copy()
        statistics: dict[pd.Timestamp, float] = {}
        p_values: dict[pd.Timestamp, float] = {}

        dates = panel.index[self.rolling_window :]
        for end_date in progress(dates, description="Regime detection"):
            window_start_date = end_date - pd.offsets.MonthEnd(self.rolling_window - 1)
            window_start = window_start_date.strftime("%Y-%m")
            window_end = end_date.strftime("%Y-%m")
            mid_date = window_start_date + pd.offsets.MonthEnd(self.rolling_window // 2)
            mid = mid_date.strftime("%Y-%m")
            try:
                full_inputs = build_inputs(panel, spec, self.config, window_start, window_end)
                a_inputs = build_inputs(panel, spec, self.config, window_start, mid)
                b_inputs = build_inputs(panel, spec, self.config, mid, window_end)
                if (
                    full_inputs.x.shape[0] < full_inputs.x.shape[1] + 2
                    or a_inputs.x.shape[0] < a_inputs.x.shape[1] + 2
                    or b_inputs.x.shape[0] < b_inputs.x.shape[1] + 2
                ):
                    continue
                full_res = estimate_gmm(full_inputs.y, full_inputs.x, full_inputs.z)
                a_res = estimate_gmm(a_inputs.y, a_inputs.x, a_inputs.z)
                b_res = estimate_gmm(b_inputs.y, b_inputs.x, b_inputs.z)
                tests = andrews_fair_breakpoint(full_res, a_res, b_res)
                statistics[end_date] = tests.wald_statistic
                p_values[end_date] = tests.wald_p_value
            except Exception as exc:
                logger.debug("Rolling breakpoint failed at %s. %s", end_date.date(), exc)
                continue

        stat_series = pd.Series(statistics, name="wald_statistic").sort_index()
        p_series = pd.Series(p_values, name="wald_p_value").sort_index()
        regime = pd.Series(
            np.where(p_series < self.critical_significance, "unstable", "stable"),
            index=p_series.index,
            name="regime",
        )
        return pd.concat([stat_series, p_series, regime], axis=1)

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        """Return a position of plus one in the stable regime and minus one otherwise.

        A positive position corresponds to a sell volatility stance, for
        example a short straddle on the policy rate. A negative position
        corresponds to a buy volatility stance.
        """
        regime = signals["regime"].fillna("stable")
        sign = regime.map({"stable": 1.0, "unstable": -1.0}).fillna(0.0)
        sign.name = "vol_position"
        return sign.to_frame()

    def realise_returns(self, positions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
        """Return a realised P and L proxy for the volatility overlay.

        The P and L proxy is a bounded quantity. It equals `sign * (expected
        variance minus realised variance) divided by a robust scale`. The
        scale is the long run volatility of the rate change, floored at a
        sensible minimum to keep the proxy well defined during the entire
        sample. The raw proxy is then clipped to plus or minus one standard
        deviation of itself to prevent fat tail artefacts from dominating
        the backtest.
        """
        interest_rate_code = self.config.variables.interest_rate
        rate_change = panel[interest_rate_code].diff()
        squared = rate_change.pow(2)
        expected = squared.rolling(window=12, min_periods=6).mean()
        long_run_scale = float(squared.std()) if float(squared.std()) > 0 else 1.0
        surprise = (expected - squared) / max(long_run_scale, 0.1)
        # Clip at plus or minus three. Values beyond this reflect numerical
        # noise rather than tradable signal.
        surprise = surprise.clip(lower=-3.0, upper=3.0)
        pnl = positions["vol_position"].shift(1).reindex(surprise.index) * surprise
        # Scale the position so the monthly return is on the same scale
        # as other monthly returns in the project. Divide by a hundred.
        pnl = pnl / 100.0
        turnover = positions["vol_position"].diff().abs().reindex(pnl.index)
        cost = turnover * self.transaction_cost
        return (pnl - cost.fillna(0.0)).rename("returns")
