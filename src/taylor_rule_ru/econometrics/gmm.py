"""Generalized Method of Moments estimator.

The estimator targets linear moment conditions of the form
`E[z_t * (y_t - x_t_prime * theta)] = 0` where `z_t` is a vector of
instruments, `x_t` is a vector of regressors, and `y_t` is the
dependent variable. The implementation supports one stage and two stage
estimation. The weighting matrix of the second stage is the inverse of
the HAC covariance of the moment conditions computed at the first stage
estimate. The HAC covariance follows Newey and West (1987) with a
Bartlett kernel and an automatic bandwidth.

The numerical core is numba accelerated for the moment function and for
the HAC computation. The linear algebra relies on numpy `solve` for
stability.

Notes on interest rate smoothing
--------------------------------
Several specifications of the thesis include a lag of the dependent
variable on the right hand side. The smoothing term is treated as a
regular regressor in the moment condition. The long run coefficients are
recovered by dividing the short run coefficients by one minus the
autoregressive coefficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numba import njit

from .hac import newey_west_hac, optimal_bandwidth_newey_west_1994


@dataclass
class GMMResult:
    """Container with the output of a GMM estimation."""

    coefficients: np.ndarray
    covariance: np.ndarray
    standard_errors: np.ndarray
    t_statistics: np.ndarray
    p_values: np.ndarray
    j_statistic: float
    j_degrees_of_freedom: int
    j_p_value: float
    residuals: np.ndarray
    fitted_values: np.ndarray
    weighting_matrix: np.ndarray
    instruments: np.ndarray
    regressors: np.ndarray
    dependent: np.ndarray
    bandwidth: int
    regressor_names: list
    instrument_names: list


@njit(cache=True, fastmath=True)
def _moments(y: np.ndarray, x: np.ndarray, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return the sample moment conditions `z_t * e_t`."""
    n, kx = x.shape
    kz = z.shape[1]
    out = np.empty((n, kz), dtype=np.float64)
    for t in range(n):
        e = y[t]
        for j in range(kx):
            e -= x[t, j] * theta[j]
        for j in range(kz):
            out[t, j] = z[t, j] * e
    return out


def _linear_gmm_closed_form(y: np.ndarray, x: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Closed form solution of a linear GMM problem.

    For linear moment conditions the first order condition is
    `(X_prime Z W Z_prime X) theta = X_prime Z W Z_prime y`.
    The closed form avoids an iterative optimiser and is numerically
    robust for the fifteen specifications of the thesis.
    """
    zx = z.T @ x
    zy = z.T @ y
    a = zx.T @ w @ zx
    b = zx.T @ w @ zy
    theta = np.linalg.solve(a, b)
    return theta


def estimate_gmm(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    regressor_names: Optional[list] = None,
    instrument_names: Optional[list] = None,
    bandwidth: Optional[int] = None,
    two_stage: bool = True,
) -> GMMResult:
    """Estimate a linear GMM model with HAC weighting.

    Parameters
    ----------
    y : ndarray of shape (n,)
    x : ndarray of shape (n, kx)
    z : ndarray of shape (n, kz) with kz at least kx
    regressor_names, instrument_names : list of str, optional
    bandwidth : int, optional
        If None the Newey and West (1994) automatic bandwidth is used.
    two_stage : bool
        If True the weighting matrix is updated once with the HAC
        covariance of the first stage residuals.

    Returns
    -------
    GMMResult
    """
    from scipy import stats as _stats

    y = np.ascontiguousarray(y, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    z = np.ascontiguousarray(z, dtype=np.float64)
    n, kx = x.shape
    kz = z.shape[1]
    if kz < kx:
        raise ValueError("Instruments must be at least as many as regressors")

    # First stage with identity weighting matrix.
    w = np.eye(kz)
    theta = _linear_gmm_closed_form(y, x, z, w)
    residuals = y - x @ theta

    if two_stage:
        g = _moments(y, x, z, theta)
        bw = bandwidth if bandwidth is not None else optimal_bandwidth_newey_west_1994(g)
        sigma = newey_west_hac(g, bw)
        # Regularise for near singular cases.
        sigma = sigma + 1.0e-10 * np.eye(kz)
        w = np.linalg.inv(sigma)
        theta = _linear_gmm_closed_form(y, x, z, w)
        residuals = y - x @ theta
    else:
        bw = bandwidth if bandwidth is not None else optimal_bandwidth_newey_west_1994(
            _moments(y, x, z, theta)
        )

    # Final HAC covariance of moments for inference.
    g_final = _moments(y, x, z, theta)
    sigma_final = newey_west_hac(g_final, bw)
    # Symmetric positive definite regularisation with scale of sigma.
    trace = float(np.trace(sigma_final)) / max(kz, 1)
    reg = max(1.0e-6 * abs(trace), 1.0e-10)
    sigma_final = sigma_final + reg * np.eye(kz)

    # For the efficient two stage estimator W_final is the inverse of
    # sigma_final. The covariance of theta then simplifies to
    # n times the inverse of the quadratic form X_prime Z W_final Z_prime X.
    # When the estimator is run in one stage the function still returns
    # a valid HAC robust covariance by evaluating the full sandwich.
    try:
        w_final = np.linalg.inv(sigma_final)
    except np.linalg.LinAlgError:
        w_final = np.linalg.pinv(sigma_final)

    zx = z.T @ x
    if two_stage:
        # Refine theta one more time with the efficient weighting.
        theta = _linear_gmm_closed_form(y, x, z, w_final)
        residuals = y - x @ theta
        g_final = _moments(y, x, z, theta)
        sigma_final = newey_west_hac(g_final, bw) + reg * np.eye(kz)
        try:
            w_final = np.linalg.inv(sigma_final)
        except np.linalg.LinAlgError:
            w_final = np.linalg.pinv(sigma_final)
        cov_theta = n * np.linalg.inv(zx.T @ w_final @ zx)
    else:
        bread = np.linalg.inv(zx.T @ w @ zx)
        meat = zx.T @ w @ sigma_final @ w @ zx
        cov_theta = n * (bread @ meat @ bread)
    se = np.sqrt(np.clip(np.diag(cov_theta), a_min=0.0, a_max=None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.where(se > 0, theta / se, np.nan)

    # J statistic of over identifying restrictions. Uses the efficient W.
    g_bar = g_final.mean(axis=0)
    j_stat = max(float(n * g_bar @ w_final @ g_bar), 0.0)
    dof = max(kz - kx, 0)
    j_p_value = 1.0 - _stats.chi2.cdf(j_stat, df=dof) if dof > 0 else float("nan")

    # Two sided p values with a normal reference.
    with np.errstate(invalid="ignore"):
        p_values = np.where(
            np.isfinite(t_stats),
            2.0 * (1.0 - _stats.norm.cdf(np.abs(t_stats))),
            np.nan,
        )

    return GMMResult(
        coefficients=theta,
        covariance=cov_theta,
        standard_errors=se,
        t_statistics=t_stats,
        p_values=p_values,
        j_statistic=float(j_stat),
        j_degrees_of_freedom=int(dof),
        j_p_value=float(j_p_value),
        residuals=residuals,
        fitted_values=x @ theta,
        weighting_matrix=w,
        instruments=z,
        regressors=x,
        dependent=y,
        bandwidth=int(bw),
        regressor_names=list(regressor_names) if regressor_names else [f"x{j}" for j in range(kx)],
        instrument_names=list(instrument_names) if instrument_names else [f"z{j}" for j in range(kz)],
    )
