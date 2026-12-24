"""From a variance forecast to a one-day Value-at-Risk."""
import numpy as np
from scipy import stats

import config


def var_from_variance(variance, level, dist="normal", dof=None):
    """VaR as a positive number: the loss that is exceeded on (1 - level) of the days.
    Returns are assumed to have mean zero. The Student-t is rescaled to have
    variance 1, so both distributions use the same variance forecast."""
    if dist == "normal":
        z = stats.norm.ppf(level)
    else:
        z = stats.t.ppf(level, dof) * np.sqrt((dof - 2) / dof)
    return z * np.sqrt(variance)


def fit_t_dof(returns):
    """Degrees of freedom of a Student-t fitted to the returns."""
    dof = stats.t.fit(returns)[0]
    return max(dof, 2.5)


def pre_sample_dof(returns):
    """Student-t degrees of freedom estimated on the returns before the
    out-of-sample period only (OOS_START), so the VaR uses no future data."""
    before = returns[returns.index < config.OOS_START]
    return fit_t_dof(before)
