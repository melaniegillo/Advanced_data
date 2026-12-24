"""Loss functions and statistical tests used to compare the models."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy   # xlogy(a, b) = a * log(b), and 0 when a = 0


# ================================================ volatility forecast losses
# y is the squared return (our variance proxy), forecast is the variance forecast.

def mse(y, forecast):
    """Squared error, one value per day."""
    return (y - forecast) ** 2


def qlike(y, forecast):
    """QLIKE loss, one value per day. This is the usual QLIKE without the
    terms that do not depend on the forecast, so it can be negative."""
    return np.log(forecast) + y / forecast


def diebold_mariano(loss_a, loss_b, lags=5):
    """Test whether two models have the same average loss.

    Returns (statistic, p-value). A negative statistic means model A has the
    smaller loss.
    """
    difference = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(difference)
    centred = difference - difference.mean()

    # Variance of the difference. Losses of nearby days are correlated, so we
    # add the covariances up to `lags` days apart (Newey-West). Further lags
    # get a smaller weight.
    variance = np.sum(centred * centred) / n
    for k in range(1, lags + 1):
        weight = 1 - k / (lags + 1)
        covariance = np.sum(centred[k:] * centred[:-k]) / n
        variance = variance + 2 * weight * covariance

    statistic = difference.mean() / np.sqrt(variance / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(statistic)))
    return statistic, p_value


def dm_vs_lstm(data, target, models, lags=5):
    """Diebold-Mariano test of the LSTM against every other model, for MSE and QLIKE.

    `data` holds the target column and one forecast column per model. Returns a
    table with one row per model and the columns 'MSE stat', 'MSE p',
    'QLIKE stat', 'QLIKE p'. A negative statistic means the LSTM has the lower loss.
    """
    rows = {}
    for m in models:
        if m == 'LSTM':
            continue
        row = {}
        for name, loss in [('MSE', mse), ('QLIKE', qlike)]:
            stat, p = diebold_mariano(loss(data[target], data['LSTM']),
                                      loss(data[target], data[m]), lags)
            row[f'{name} stat'], row[f'{name} p'] = stat, p
        rows[m] = row
    return pd.DataFrame(rows).T


# ================================================ Value-at-Risk backtests

def exceedances(returns, var):
    """1 on the days where the loss was bigger than the VaR, 0 otherwise."""
    losses = -np.asarray(returns)
    return (losses > np.asarray(var)).astype(int)


def kupiec_test(hits, level):
    """Kupiec test: is the share of exceedances equal to 1 - level?
    Returns (statistic, p-value)."""
    n = len(hits)
    x = int(np.sum(hits))          # number of exceedances
    expected = 1 - level           # e.g. 5% for a 95% VaR
    observed = x / n

    # log-likelihood of the hits if the true share is `expected` ...
    log_lik_expected = xlogy(n - x, 1 - expected) + xlogy(x, expected)
    # ... and if it is the share we actually observed
    log_lik_observed = xlogy(n - x, 1 - observed) + xlogy(x, observed)

    statistic = -2 * (log_lik_expected - log_lik_observed)
    p_value = 1 - stats.chi2.cdf(statistic, 1)
    return statistic, p_value


def christoffersen_test(hits):
    """Christoffersen test: do exceedances come in clusters?

    Compares the chance of an exceedance after a normal day with the chance
    after an exceedance. If VaR works well, these two chances are the same.
    Returns (statistic, p-value).
    """
    hits = np.asarray(hits)
    yesterday = hits[:-1]
    today = hits[1:]

    # count the four possible (yesterday, today) pairs
    normal_then_normal = np.sum((yesterday == 0) & (today == 0))
    normal_then_hit = np.sum((yesterday == 0) & (today == 1))
    hit_then_normal = np.sum((yesterday == 1) & (today == 0))
    hit_then_hit = np.sum((yesterday == 1) & (today == 1))

    after_normal = normal_then_normal + normal_then_hit
    after_hit = hit_then_normal + hit_then_hit
    all_hits = normal_then_hit + hit_then_hit
    all_normal = normal_then_normal + hit_then_normal

    p_after_normal = normal_then_hit / max(after_normal, 1)
    p_after_hit = hit_then_hit / max(after_hit, 1)
    p_overall = all_hits / (after_normal + after_hit)

    # log-likelihood if the chance is the same after any day ...
    log_lik_same = xlogy(all_normal, 1 - p_overall) + xlogy(all_hits, p_overall)
    # ... and if it depends on what happened yesterday
    log_lik_different = (xlogy(normal_then_normal, 1 - p_after_normal)
                         + xlogy(normal_then_hit, p_after_normal)
                         + xlogy(hit_then_normal, 1 - p_after_hit)
                         + xlogy(hit_then_hit, p_after_hit))

    statistic = -2 * (log_lik_same - log_lik_different)
    p_value = 1 - stats.chi2.cdf(statistic, 1)
    return statistic, p_value


def conditional_coverage_test(hits, level):
    """Kupiec and Christoffersen together: right share AND no clusters."""
    statistic = kupiec_test(hits, level)[0] + christoffersen_test(hits)[0]
    p_value = 1 - stats.chi2.cdf(statistic, 2)
    return statistic, p_value


def quantile_loss(returns, var, level):
    """Pinball loss, one value per day. -VaR is treated as the (1 - level)
    quantile of the returns; a lower average loss means a better VaR."""
    tau = 1 - level
    error = np.asarray(returns) + np.asarray(var)
    return np.where(error >= 0, tau * error, (tau - 1) * error)
