"""Structural stability tests for GMM models.

Three tests are implemented.

1. The Andrews and Fair (1988) Wald statistic compares the coefficient
   vectors estimated on the two subsamples before and after a candidate
   break date. The test is a quadratic form of the difference of
   coefficients with the sum of the two sub sample covariances as the
   weighting matrix. The null hypothesis is parameter constancy.

2. The Andrews and Fair (1988) LR type statistic is the difference
   between the restricted J statistic, which is the J statistic of the
   model estimated on the full sample, and the unrestricted J statistic,
   which is the sum of the J statistics of the two sub samples. Under
   the null the difference has a chi square distribution with degrees of
   freedom equal to the number of parameters.

3. The Hall and Sen (1999) O statistic tests the stability of the over
   identifying restrictions. The O statistic equals the sum of the two
   sub sample J statistics. Under the null of stability the statistic
   has a chi square distribution with degrees of freedom equal to twice
   the number of over identifying restrictions minus one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import stats

from .gmm import GMMResult, estimate_gmm


@dataclass
class BreakpointTests:
    """Output container of the three structural stability tests."""

    wald_statistic: float
    wald_p_value: float
    wald_degrees_of_freedom: int
    lr_statistic: float
    lr_p_value: float
    lr_degrees_of_freedom: int
    o_statistic: float
    o_p_value: float
    o_degrees_of_freedom: int


def andrews_fair_breakpoint(
    full: GMMResult,
    before: GMMResult,
    after: GMMResult,
) -> BreakpointTests:
    """Return the three structural stability statistics at a given break date.

    Parameters
    ----------
    full : GMMResult
        Estimate on the complete sample.
    before : GMMResult
        Estimate on the observations strictly before the break date.
    after : GMMResult
        Estimate on the observations from the break date onwards.

    Returns
    -------
    BreakpointTests
    """
    theta_a = before.coefficients
    theta_b = after.coefficients
    diff = theta_a - theta_b
    v = before.covariance + after.covariance
    # Regularise against near singular aggregate covariance.
    v = v + 1.0e-10 * np.eye(v.shape[0])
    w_stat = float(diff @ np.linalg.solve(v, diff))
    dof_w = int(theta_a.shape[0])
    w_p = float(1.0 - stats.chi2.cdf(w_stat, df=dof_w))

    # LR type statistic. Observations are weighted by the sample size.
    j_full = full.j_statistic
    j_before = before.j_statistic
    j_after = after.j_statistic
    lr_stat = float(j_full - (j_before + j_after))
    # Degrees of freedom equal the number of coefficients.
    dof_lr = int(theta_a.shape[0])
    lr_stat = max(lr_stat, 0.0)
    lr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=dof_lr))

    # O statistic.
    o_stat = float(j_before + j_after)
    # Degrees of freedom equal 2 times the number of over identifying
    # restrictions.
    dof_o = 2 * int(before.j_degrees_of_freedom)
    if dof_o <= 0:
        o_p = float("nan")
    else:
        o_p = float(1.0 - stats.chi2.cdf(o_stat, df=dof_o))

    return BreakpointTests(
        wald_statistic=w_stat,
        wald_p_value=w_p,
        wald_degrees_of_freedom=dof_w,
        lr_statistic=lr_stat,
        lr_p_value=lr_p,
        lr_degrees_of_freedom=dof_lr,
        o_statistic=o_stat,
        o_p_value=o_p,
        o_degrees_of_freedom=dof_o,
    )


def j_difference_test(restricted: GMMResult, unrestricted: GMMResult) -> tuple:
    """Return the p value of the difference of two J statistics.

    The test compares a nested pair of specifications. The restricted
    model is a subset of the unrestricted one. Under the null the
    difference of J statistics has a chi square distribution with
    degrees of freedom equal to the number of additional parameters.
    """
    diff = float(restricted.j_statistic - unrestricted.j_statistic)
    dof = int(unrestricted.regressors.shape[1] - restricted.regressors.shape[1])
    diff = max(diff, 0.0)
    if dof <= 0:
        return diff, float("nan"), dof
    p = float(1.0 - stats.chi2.cdf(diff, df=dof))
    return diff, p, dof
