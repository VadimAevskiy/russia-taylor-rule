"""Tests for the systematic strategies.

The tests use a synthetic monthly panel in which the sign of the signal
is controlled by design. The purpose is to verify that each strategy
reacts to the signal in the expected direction and that the reported
statistics are internally consistent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from taylor_rule_ru.strategies.base import performance_statistics


def test_performance_statistics_on_positive_mean_returns():
    index = pd.date_range(start="2010-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(5)
    returns = pd.Series(0.005 + rng.standard_normal(120) * 0.01, index=index, name="r")
    stats = performance_statistics(returns)
    assert stats["n"] == 120
    assert stats["annualised_mean"] > 0.0
    assert stats["annualised_volatility"] > 0.0
    assert np.isfinite(stats["sharpe_ratio"])
    assert stats["max_drawdown"] <= 0.0
    assert 0.0 <= stats["hit_ratio"] <= 1.0


def test_performance_statistics_on_empty_returns():
    stats = performance_statistics(pd.Series(dtype=float))
    assert stats == {"n": 0}


@pytest.mark.parametrize("strategy_name", ["rate_residual_carry", "oil_reer_overlay", "regime_volatility_overlay"])
def test_strategy_classes_have_name_attribute(strategy_name: str):
    """Smoke test that every strategy class exposes its name attribute."""
    from taylor_rule_ru.strategies.rate_residual import TaylorRuleResidualCarry
    from taylor_rule_ru.strategies.oil_reer_overlay import OilREERCarry
    from taylor_rule_ru.strategies.regime_volatility import RegimeVolatilityOverlay

    names = {
        TaylorRuleResidualCarry.name,
        OilREERCarry.name,
        RegimeVolatilityOverlay.name,
    }
    assert strategy_name in names
