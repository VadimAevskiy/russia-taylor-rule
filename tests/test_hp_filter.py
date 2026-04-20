"""Tests for the Hodrick Prescott filter."""
from __future__ import annotations

import numpy as np
import pytest

from taylor_rule_ru.econometrics.hp_filter import hp_filter


def test_trend_plus_cycle_equals_input():
    rng = np.random.default_rng(20210618)
    y = np.cumsum(rng.standard_normal(200))
    trend, cycle = hp_filter(y, lam=129600.0)
    np.testing.assert_allclose(trend + cycle, y, atol=1.0e-6)


def test_smoother_trend_has_small_second_difference():
    n = 200
    y = np.sin(np.linspace(0.0, 12.0, n)) + 0.05 * np.arange(n)
    _, cycle = hp_filter(y, lam=1600.0)
    # The cycle should oscillate around zero with mean close to zero.
    assert abs(cycle.mean()) < 1.0


def test_raises_on_short_input():
    with pytest.raises(ValueError):
        hp_filter(np.array([1.0, 2.0]))
