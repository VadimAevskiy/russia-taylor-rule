"""Heteroscedasticity and autocorrelation consistent covariance.

The covariance estimator follows Newey and West (1987) with a Bartlett
kernel. The automatic bandwidth selector follows Newey and West (1994).
The inner loops are accelerated with numba.

The main entry point returns the covariance of the sample moment
condition `g_t` of shape `(n, k)` where `n` is the number of observations
and `k` is the number of moment conditions.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True, parallel=True)
def _hac_bartlett(g: np.ndarray, bandwidth: int) -> np.ndarray:
    """Return the HAC covariance with a Bartlett kernel.

    The weight at lag `h` is `1 - h / (bandwidth + 1)` for `h` from zero
    to `bandwidth`.
    """
    n, k = g.shape
    sigma = np.zeros((k, k), dtype=np.float64)
    # Lag zero contribution.
    for i in range(k):
        for j in range(k):
            s = 0.0
            for t in range(n):
                s += g[t, i] * g[t, j]
            sigma[i, j] = s / n
    # Lag contributions weighted by Bartlett kernel.
    for h in prange(1, bandwidth + 1):
        w = 1.0 - h / (bandwidth + 1.0)
        for i in range(k):
            for j in range(k):
                s = 0.0
                for t in range(h, n):
                    s += g[t, i] * g[t - h, j]
                sigma[i, j] += w * (s / n)
                # Add the transpose contribution.
                sigma[j, i] += w * (s / n)
    return sigma


def newey_west_hac(g: np.ndarray, bandwidth: int) -> np.ndarray:
    """Return the HAC covariance of the sample moments.

    Parameters
    ----------
    g : ndarray of shape (n, k)
        Time series of moment conditions.
    bandwidth : int
        Kernel bandwidth. Must be non negative.

    Returns
    -------
    sigma : ndarray of shape (k, k)
        HAC covariance matrix.
    """
    g = np.ascontiguousarray(g, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError("Input must be two dimensional")
    if bandwidth < 0:
        raise ValueError("Bandwidth must be non negative")
    # Symmetrise to avoid accumulated numerical asymmetry from prange.
    sigma = _hac_bartlett(g, int(bandwidth))
    return 0.5 * (sigma + sigma.T)


def optimal_bandwidth_newey_west_1994(g: np.ndarray, max_lag: int | None = None) -> int:
    """Return the automatic bandwidth of Newey and West (1994).

    The procedure follows equations from the paper with the default
    weight vector equal to one across moments. The maximum lag grows
    with the sample size through `floor(4 * (n / 100) ** (2 / 9))`.
    """
    g = np.ascontiguousarray(g, dtype=np.float64)
    n = g.shape[0]
    if max_lag is None:
        max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        max_lag = max(max_lag, 1)
    h = g.sum(axis=1)
    sigma_0 = np.dot(h, h) / n
    sigma_j = np.zeros(max_lag)
    for j in range(1, max_lag + 1):
        sigma_j[j - 1] = np.dot(h[j:], h[:-j]) / n
    s_0 = sigma_0 + 2.0 * sigma_j.sum()
    s_q = 2.0 * np.sum(np.arange(1, max_lag + 1) ** 2 * sigma_j)
    if s_0 <= 0 or np.isclose(s_0, 0.0):
        return max_lag
    gamma = 1.1447 * ((s_q / s_0) ** 2) ** (1.0 / 3.0)
    bandwidth = int(np.floor(gamma * n ** (1.0 / 3.0)))
    # Cap at the safety ceiling so the HAC matrix stays well conditioned
    # when the automatic rule is aggressive on small samples.
    bandwidth = min(bandwidth, max_lag)
    return max(bandwidth, 1)
