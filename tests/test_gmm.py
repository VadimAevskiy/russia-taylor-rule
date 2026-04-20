"""Tests for the GMM estimator.

The most informative sanity check is that on a just identified linear
model the GMM estimate coincides with ordinary least squares. This
property holds because the moment condition becomes the normal equation
and the weighting matrix drops out. The tests below verify this
property and a few additional conditions.
"""
from __future__ import annotations

import numpy as np

from taylor_rule_ru.econometrics.gmm import estimate_gmm


def test_just_identified_matches_ols():
    rng = np.random.default_rng(42)
    n, k = 400, 3
    x = rng.standard_normal((n, k))
    true_beta = np.array([0.5, -1.2, 0.3])
    eps = rng.standard_normal(n) * 0.1
    y = x @ true_beta + eps
    # In the just identified case the instruments are the regressors.
    result = estimate_gmm(y, x, x)
    ols = np.linalg.solve(x.T @ x, x.T @ y)
    np.testing.assert_allclose(result.coefficients, ols, atol=1.0e-6)


def test_over_identified_produces_j_statistic():
    rng = np.random.default_rng(7)
    n = 500
    z = rng.standard_normal((n, 4))
    true_beta = np.array([0.4, -0.6])
    x = z @ np.array([[1.0, 0.0], [0.5, 1.0], [0.0, 0.3], [-0.1, 0.2]])
    eps = rng.standard_normal(n) * 0.2
    y = x @ true_beta + eps
    result = estimate_gmm(y, x, z)
    assert result.j_degrees_of_freedom == 2
    assert not np.isnan(result.j_statistic)
    assert result.j_statistic >= 0.0


def test_standard_errors_shrink_with_sample_size():
    rng = np.random.default_rng(101)
    errors_small = []
    errors_large = []
    for seed_shift, target in ((0, errors_small), (1, errors_large)):
        n = 200 if target is errors_small else 2000
        rng_local = np.random.default_rng(200 + seed_shift)
        x = rng_local.standard_normal((n, 2))
        y = x @ np.array([1.0, -0.5]) + rng_local.standard_normal(n) * 0.3
        res = estimate_gmm(y, x, x)
        target.append(float(res.standard_errors[0]))
    # Ratio should be roughly the square root of ten.
    assert errors_small[0] > errors_large[0]
