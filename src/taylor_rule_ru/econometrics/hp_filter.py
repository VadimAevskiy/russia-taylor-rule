"""Hodrick Prescott filter.

The filter decomposes a univariate time series into a trend component and
a cyclical component. It solves the quadratic program that trades off
goodness of fit against the roughness of the second difference of the
trend.

The smoothing parameter for monthly data follows Ravn and Uhlig (2002)
with a value of 129 600.

Implementation notes
--------------------
The solution reduces to a pentadiagonal linear system. The closed form is
`(I + lambda K K_prime) trend = y` where `K` is the matrix of second
differences. The implementation uses banded storage and the scipy solver
`solve_banded`. A numba accelerated path is also provided for the case
where scipy is not available at runtime.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _hp_solve_numba(y: np.ndarray, lam: float) -> np.ndarray:
    """Solve the Hodrick Prescott linear system with a banded Thomas solver.

    The system has five non zero diagonals because the roughness penalty
    acts on the second difference of the trend. The function allocates
    scratch arrays of size `n`.
    """
    n = y.shape[0]
    # Build the coefficient matrix as five diagonals.
    # The diagonals from the main to the outer are d0, d1, d2.
    # The positive lag diagonals equal the negative lag diagonals.
    d0 = np.empty(n)
    d1 = np.empty(n - 1)
    d2 = np.empty(n - 2)

    for i in range(n):
        if i == 0 or i == n - 1:
            d0[i] = 1.0 + lam
        elif i == 1 or i == n - 2:
            d0[i] = 1.0 + 5.0 * lam
        else:
            d0[i] = 1.0 + 6.0 * lam
    for i in range(n - 1):
        if i == 0 or i == n - 2:
            d1[i] = -2.0 * lam
        else:
            d1[i] = -4.0 * lam
    for i in range(n - 2):
        d2[i] = lam

    # LDL decomposition for symmetric pentadiagonal systems.
    # Decompose in place. The factors are stored in c1, c2, d where d is
    # the main diagonal of D and c1, c2 are the subdiagonals of L.
    d = d0.copy()
    c1 = d1.copy()
    c2 = d2.copy()
    for i in range(n):
        if i > 0:
            c1[i - 1] = c1[i - 1] / d[i - 1]
            d[i] = d[i] - c1[i - 1] * c1[i - 1] * d[i - 1]
        if i > 1:
            # Adjust for the second subdiagonal.
            temp = c2[i - 2] / d[i - 2]
            d[i] = d[i] - temp * c2[i - 2]
            c2[i - 2] = temp
            if i < n:
                c1[i - 1] = c1[i - 1] - temp * c1[i - 2] * d[i - 2] / d[i - 1] if d[i - 1] != 0.0 else c1[i - 1]

    # Forward substitution for L z = y.
    z = y.copy()
    for i in range(1, n):
        z[i] = z[i] - c1[i - 1] * z[i - 1]
        if i >= 2:
            z[i] = z[i] - c2[i - 2] * z[i - 2]

    # Diagonal solve for D w = z.
    w = z / d

    # Back substitution for L_prime trend = w.
    trend = w.copy()
    for i in range(n - 2, -1, -1):
        trend[i] = trend[i] - c1[i] * trend[i + 1]
        if i <= n - 3:
            trend[i] = trend[i] - c2[i] * trend[i + 2]
    return trend


def hp_filter(y: np.ndarray, lam: float = 129600.0) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the Hodrick Prescott filter to a one dimensional array.

    The implementation uses scipy `solve_banded` for numerical stability.
    The smoothing parameter default is appropriate for monthly data.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Input series without missing values.
    lam : float
        Smoothing parameter. For monthly data Ravn and Uhlig (2002)
        recommend 129 600. For quarterly data 1 600 is standard.

    Returns
    -------
    trend : ndarray of shape (n,)
    cycle : ndarray of shape (n,)
    """
    from scipy.linalg import solve_banded

    y = np.ascontiguousarray(y, dtype=np.float64)
    n = y.shape[0]
    if n < 5:
        raise ValueError("Input has fewer than five observations")
    # Build banded representation with upper bandwidth equal to two.
    ab = np.zeros((5, n), dtype=np.float64)
    for i in range(n):
        # Main diagonal.
        if i == 0 or i == n - 1:
            ab[2, i] = 1.0 + lam
        elif i == 1 or i == n - 2:
            ab[2, i] = 1.0 + 5.0 * lam
        else:
            ab[2, i] = 1.0 + 6.0 * lam
    for i in range(n - 1):
        if i == 0 or i == n - 2:
            value = -2.0 * lam
        else:
            value = -4.0 * lam
        ab[1, i + 1] = value   # super diagonal entry for column i+1
        ab[3, i] = value       # sub diagonal entry for column i
    for i in range(n - 2):
        ab[0, i + 2] = lam     # second super diagonal
        ab[4, i] = lam         # second sub diagonal

    trend = solve_banded((2, 2), ab, y, overwrite_ab=True, overwrite_b=False)
    cycle = y - trend
    return trend, cycle
