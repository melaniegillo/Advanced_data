"""Stage 07 - Lag check for the Diebold-Mariano tests.

The main tests use 5 Newey-West lags, which covers the 4-day overlap of the
5-day target. If the loss differences stay correlated for longer, 5 lags make
the p-values too small. This stage repeats the tests with 10 and 21 lags (two
weeks and one month of trading days) on the forecasts saved by stage 03.
No model is refitted, so it takes a few seconds.

Saves results/lag_check.csv (all samples) and tables/table8_lag_check.tex.
Run from the project folder:  python src/07_lag_check.py
"""
import pandas as pd

import config
import evaluation as ev

LAGS = [5, 10, 21]
LOSSES = ['QLIKE', 'MSE']
MODELS = list(config.MODEL_SETTINGS)

df5 = pd.read_csv(config.RESULTS / 'vol_forecasts_5d.csv', index_col=0, parse_dates=True)
samples = {
    'all days': df5,
    'stressed days': df5[df5['vix_lag'] > config.STRESS_VIX],
    'without 2020': df5[df5.index.year != 2020],
}

# p-value of the LSTM against each model, for every sample, loss and number of lags
blocks = []
for sample, data in samples.items():
    tests = {lags: ev.dm_vs_lstm(data, 'y5', MODELS, lags) for lags in LAGS}
    block = pd.DataFrame({f'{loss}, {lags} lags': tests[lags][f'{loss} p']
                          for loss in LOSSES for lags in LAGS})
    block.index = pd.MultiIndex.from_product([[sample], block.index], names=['sample', 'model'])
    blocks.append(block)
table = pd.concat(blocks)
table.to_csv(config.RESULTS / 'lag_check.csv')
print(table.round(3).to_string())

# Table 8: all days and stressed days, one block of rows for each
config.TABLES.mkdir(exist_ok=True)
paper = table.loc[['all days', 'stressed days']]
paper.columns = pd.MultiIndex.from_product([LOSSES, [f'{lags} lags' for lags in LAGS]])
paper.index.names = [None, None]
paper.to_latex(config.TABLES / 'table8_lag_check.tex', escape=True, multirow=False,
               float_format=lambda x: f'{x:.3f}')
