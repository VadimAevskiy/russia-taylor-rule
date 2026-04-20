"""Tests for the Newey West HAC covariance."""
from __future__ import annotations

import numpy as np

from taylor_rule_ru.econometrics.hac import (
    newey_west_hac,
    optimal_bandwidth_newey_west_1994,
)


def test_zero_bandwidth_recovers_empirical_covariance():
    rng = np.random.default_rng(1)
    g = rng.standard_normal((500, 3))
    hac = newey_west_hac(g, bandwidth=0)
    empirical = g.T @ g / g.shape[0]
    np.testing.assert_allclose(hac, empirical, atol=1.0e-8)


def test_symmetry_of_hac():
    rng = np.random.default_rng(2)
    g = rng.standard_normal((200, 4))
    hac = newey_west_hac(g, bandwidth=6)
    np.testing.assert_allclose(hac, hac.T, atol=1.0e-8)


def test_automatic_bandwidth_is_positive():
    rng = np.random.default_rng(3)
    # Create a small amount of serial correlation through an AR one.
    n = 300
    eps = rng.standard_normal(n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + eps[t]
    g = x.reshape(-1, 1)
    bandwidth = optimal_bandwidth_newey_west_1994(g)
    assert bandwidth >= 1
