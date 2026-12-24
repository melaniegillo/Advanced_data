"""Stage 03 - Volatility forecasts.

Rolling out-of-sample variance forecasts, from 2012 onwards, for two targets:
- 5-day target y5 (main target, H1 and H3): average squared return over days
  t to t+4, forecast at the close of day t-1.
- 1-day target y: squared return of day t. Used for the Value-at-Risk (H2) and
  as a robustness check.

Models (they live in models.py):
- GARCH and GJR-GARCH (classical baselines, Student-t errors). For y5, the
  average of the 1- to 5-day-ahead variance forecasts.
- HAR: linear regression on yesterday / last-week / last-month squared returns
- HAR-X: the same plus the lagged VIX (a fairer baseline for the models that
  also see the VIX)
- GPR: Gaussian process regression on the HAR-X inputs (in logs)
- LSTM: reads the last 22 days of squared returns and VIX, trained with the
  QLIKE loss

HAR, GPR and the LSTM are trained directly on the target. Each model is refitted
every 21 trading days on a rolling window (see config.py). A forecast for day t
only uses data up to t-1. For y5, the last 4 days of each training window are
not used for fitting, because their target includes returns from the test period.

Reads data/processed/dataset.csv, writes results/vol_forecasts_5d.csv and
results/vol_forecasts.csv. This is the slow stage (about 14 minutes on a laptop CPU).
Run from the project folder:  python src/03_volatility_forecasts.py
"""
import time
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import config
import models

# The Gaussian process often finds that one input is not useful and pushes its
# length scale to the upper bound. That is expected, so the warning is hidden.
warnings.filterwarnings('ignore', category=ConvergenceWarning)

dataset = pd.read_csv(config.PROCESSED / 'dataset.csv', index_col=0, parse_dates=True)
print('out-of-sample period starts', config.OOS_START)

forecasts = {}
for target in ['y5', 'y']:
    forecasts[target] = {}
    for name in config.MODEL_SETTINGS:
        start = time.time()
        forecasts[target][name] = models.rolling_forecast(name, dataset, target)
        print(f'{target:3s} {name:10s} done in {time.time() - start:5.0f} s', flush=True)
    forecasts[target] = pd.DataFrame(forecasts[target])

# store forecasts next to the realised values so the next stage needs only these files
config.RESULTS.mkdir(exist_ok=True)

out = dataset.loc[forecasts['y'].index, ['r', 'y', 'vix_lag']].join(forecasts['y'])
out.to_csv(config.RESULTS / 'vol_forecasts.csv')

# the last 4 days have no 5-day target yet, so they are dropped here
out5 = dataset.loc[forecasts['y5'].index, ['r', 'y5', 'vix_lag']].join(forecasts['y5']).dropna()
out5.to_csv(config.RESULTS / 'vol_forecasts_5d.csv')
print(out5.describe().round(2).to_string())
