"""Stage 02 - Prepare the data.

Steps:
1. Convert the USD ETF prices to CHF with the USD/CHF rate.
2. Combine them into one portfolio (fixed weights, rebalanced daily) and take
   its daily log return.
3. Build the two targets and the lagged features used by the models:
   - y : squared return of day t (1-day realised variance, used for VaR)
   - y5: average squared return of days t to t+4 (5-day realised variance,
         main target for H1 and H3)

Cleaning choices:
- FX rate missing on a US trading day -> use the previous day's rate.
- VIX missing on a day -> use the previous day's VIX.
- Days without US trading are dropped (the portfolio is mostly US assets).
- The first month is lost to the 22-day rolling features.

Reads data/clean/, writes data/processed/dataset.csv.
Run from the project folder:  python src/02_prepare_data.py
"""
import config
import data
import features
import portfolio

etfs, vix, usdchf = data.load_clean()
print('missing FX on ETF trading days:', usdchf.reindex(etfs.index).isna().sum())
print('missing VIX on ETF trading days:', vix.reindex(etfs.index).isna().sum())

returns = portfolio.chf_portfolio_returns(etfs, usdchf)
dataset = features.build_dataset(returns, vix)
print('dataset:', dataset.shape)

# sanity checks: no gaps, no duplicates, no zero-variance days that would break the logs
assert dataset.index.is_monotonic_increasing and dataset.index.is_unique
# the 5-day target y5 needs 4 future days, so it is missing only on the last 4 days
assert not dataset.drop(columns='y5').isna().any().any()
assert dataset['y5'].isna().sum() == 4 and dataset['y5'].iloc[:-4].notna().all()
print('days with exactly zero return:', (dataset['r'] == 0).sum())
print(dataset.describe().round(2).to_string())

config.PROCESSED.mkdir(parents=True, exist_ok=True)
dataset.to_csv(config.PROCESSED / 'dataset.csv')
print('saved', config.PROCESSED / 'dataset.csv')
