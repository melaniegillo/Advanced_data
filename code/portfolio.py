"""Step 2a: turn USD ETF prices into the daily return of a CHF portfolio."""
import numpy as np
import pandas as pd

import config


def chf_portfolio_returns(prices_usd, usdchf):
    """Daily log return (in percent) of the CHF-denominated portfolio.

    usdchf is Swiss francs per dollar. On US trading days with no FX fixing
    (e.g. a Swiss holiday) we reuse the last available rate.
    """
    fx = usdchf.reindex(prices_usd.index).ffill()
    prices_chf = prices_usd.mul(fx, axis=0)
    simple_returns = prices_chf.pct_change().dropna()

    weights = pd.Series(config.WEIGHTS)[simple_returns.columns]
    portfolio = (simple_returns * weights).sum(axis=1)   # weights reset to target each day
    return 100 * np.log1p(portfolio).rename("r")
