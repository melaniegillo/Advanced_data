"""Stage 01 - Load the data.

Reads the Excel files in data/raw/ and saves clean CSV files in data/clean/.

The files were exported from the university's financial data center
(daily, 3 Jan 2005 - 31 Dec 2025):
    spy.xlsx, ief.xlsx, gld.xlsx   ETF close prices in USD
    vix.xlsx                       VIX close
    usdchf.xlsx                    USD/CHF close (Swiss francs per dollar, bid)

Important: the ETF prices are plain closing prices, NOT adjusted for dividends.
Returns are therefore price returns, and every ex-dividend day shows up as a
small drop (mostly visible for IEF, which pays monthly). This is mentioned as a
limitation in the paper.

Cleaning done here: SPY and GLD list some holidays with an empty price, these
rows are dropped. Only days where all three ETFs have a price are kept.

Run from the project folder:  python src/01_load_data.py
"""
import data

etfs, vix, usdchf = data.build_clean_files()
print('ETF prices:', etfs.shape, etfs.index.min().date(), 'to', etfs.index.max().date())
print('VIX       :', vix.shape, vix.index.min().date(), 'to', vix.index.max().date())
print('USD/CHF   :', usdchf.shape, usdchf.index.min().date(), 'to', usdchf.index.max().date())

# quick checks: no gaps, no duplicate dates, prices are positive
assert not etfs.isna().any().any() and not vix.isna().any() and not usdchf.isna().any()
assert etfs.index.is_unique and vix.index.is_unique and usdchf.index.is_unique
assert (etfs > 0).all().all() and (vix > 0).all() and (usdchf > 0).all()
print(etfs.tail())
