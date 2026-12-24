"""Stage 06 - How much do the LSTM results depend on its random start?

The LSTM starts training from random weights. The seeds are fixed (config.py),
so the same machine and library versions give the same numbers on every run.
On a different machine or PyTorch version the floating-point arithmetic can
differ slightly, and training can turn such tiny differences into visibly
different forecasts. This stage measures how much that matters: it retrains the
LSTM with two other sets of three seeds and repeats the main tests.

Reads data/processed/dataset.csv and the results of stages 03-04.
Writes results/lstm_seed_check_5d.csv, results/lstm_seed_check_1d.csv,
results/seed_check.csv and tables/table7_seed_check.tex.
Slow: about 20 minutes (four LSTM runs).
Run from the project folder:  python src/06_lstm_seed_check.py
"""
import time

import pandas as pd

import config
import evaluation as ev
import models
import var

MODELS = list(config.MODEL_SETTINGS)
SEED_SETS = {'seeds 0,1,2 (main)': [0, 1, 2], 'seeds 3,4,5': [3, 4, 5], 'seeds 6,7,8': [6, 7, 8]}
MAIN = 'seeds 0,1,2 (main)'

dataset = pd.read_csv(config.PROCESSED / 'dataset.csv', index_col=0, parse_dates=True)
fc5 = pd.read_csv(config.RESULTS / 'vol_forecasts_5d.csv', index_col=0, parse_dates=True)
fc1 = pd.read_csv(config.RESULTS / 'vol_forecasts.csv', index_col=0, parse_dates=True)

# ---- LSTM forecasts for each seed set (the main seeds come from stage 03)
lstm5 = pd.DataFrame({MAIN: fc5['LSTM']})
lstm1 = pd.DataFrame({MAIN: fc1['LSTM']})
for label, seeds in SEED_SETS.items():
    if label == MAIN:
        continue
    for target, table in [('y5', lstm5), ('y', lstm1)]:
        start = time.time()
        forecast = models.rolling_forecast('LSTM', dataset, target, seeds=seeds)
        table[label] = forecast.loc[table.index]
        print(f'{label} {target:3s} done in {time.time() - start:4.0f} s', flush=True)
lstm5.to_csv(config.RESULTS / 'lstm_seed_check_5d.csv')
lstm1.to_csv(config.RESULTS / 'lstm_seed_check_1d.csv')

# ---- repeat the main tests with each seed set
stress = fc5['vix_lag'] > config.STRESS_VIX
dof = var.pre_sample_dof(dataset['r'])

rows = {}
for label in SEED_SETS:
    # the stage 03 forecasts, with the LSTM column replaced by this seed set
    data5 = fc5.assign(LSTM=lstm5[label])
    tests_all = ev.dm_vs_lstm(data5, 'y5', MODELS)
    tests_stress = ev.dm_vs_lstm(data5[stress], 'y5', MODELS)

    v = var.var_from_variance(lstm1[label], 0.99, 't', dof)
    hits = ev.exceedances(fc1['r'], v)
    rows[label] = {
        'QLIKE, 5-day': ev.qlike(data5['y5'], data5['LSTM']).mean(),
        'p vs GARCH (QLIKE)': tests_all.loc['GARCH', 'QLIKE p'],
        'p vs HAR-X (MSE)': tests_all.loc['HAR-X', 'MSE p'],
        'stress: p vs GARCH (QLIKE)': tests_stress.loc['GARCH', 'QLIKE p'],
        '99% t-VaR rate (%)': 100 * hits.mean(),
        'Kupiec p': ev.kupiec_test(hits, 0.99)[1],
        'Christ. p': ev.christoffersen_test(hits)[1],
    }
seed_check = pd.DataFrame(rows).T
seed_check.to_csv(config.RESULTS / 'seed_check.csv')
seed_check.to_latex(config.TABLES / 'table7_seed_check.tex', escape=True,
                    float_format=lambda x: f'{x:.3f}')
print(seed_check.round(3).to_string())

# how far apart are the forecasts themselves? (median relative difference to the main seeds)
for label in SEED_SETS:
    if label != MAIN:
        rel = ((lstm5[label] - lstm5[MAIN]).abs() / lstm5[MAIN]).median()
        print(f'{label}: median relative difference of the 5-day forecasts to the main seeds: {100 * rel:.1f}%')
