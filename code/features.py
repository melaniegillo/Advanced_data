"""Step 2b: build the table that every model uses.

Targets: we only have daily closing prices, so realised variance is built from
daily returns (in percent^2):
  y   = r_t**2, the squared return of day t (1-day target, used for VaR)
  y5  = average of r**2 over days t to t+4 (5-day target, main target for H1 and H3)
Both are unbiased but y is very noisy; y5 averages out much of the noise.

All features are lagged by one day, so row t only contains information that was
known at the close of day t-1.
"""
import pandas as pd


def build_dataset(returns, vix):
    df = pd.DataFrame({"r": returns})
    df["vix"] = vix.reindex(df.index).ffill()
    df["y"] = df["r"] ** 2                       # target: variance proxy of day t

    # HAR-style features: yesterday, last week, last month
    df["rv_d"] = df["y"].shift(1)
    df["rv_w"] = df["y"].rolling(5).mean().shift(1)
    df["rv_m"] = df["y"].rolling(22).mean().shift(1)

    # VIX is annualised vol in %, so VIX^2/252 is a daily variance in percent^2
    df["vix_var"] = (df["vix"] ** 2 / 252).shift(1)
    df["vix_lag"] = df["vix"].shift(1)           # used to flag stress days
    df = df.dropna()

    # Main target (H1, H3): realised variance over the next 5 trading days,
    # i.e. the average of r^2 over days t, t+1, ..., t+4. It is forecast at the
    # close of day t-1, like y. It is missing for the last 4 days of the sample.
    df["y5"] = df["y"].rolling(5).mean().shift(-4)
    return df
