"""Stage 05 - Figures and tables for the paper.

Every figure in figures/ and every table in tables/ that appears in the paper is
produced here, from the files written by stages 02-04.
Run from the project folder:  python src/05_figures_and_tables.py
"""
import matplotlib
matplotlib.use('Agg')   # save the figures to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import var

config.FIGURES.mkdir(exist_ok=True)
config.TABLES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})

dataset = pd.read_csv(config.PROCESSED / 'dataset.csv', index_col=0, parse_dates=True)
fc = pd.read_csv(config.RESULTS / 'vol_forecasts.csv', index_col=0, parse_dates=True)       # 1-day target (VaR)
fc5 = pd.read_csv(config.RESULTS / 'vol_forecasts_5d.csv', index_col=0, parse_dates=True)  # 5-day target (H1, H3)
MODELS = list(config.MODEL_SETTINGS)


def save_table(table, name, decimals=3):
    """Save a table as a LaTeX tabular for the paper (booktabs style).
    escape=True turns characters such as % and _ into valid LaTeX."""
    table.to_latex(config.TABLES / name, escape=True, na_rep='',
                   float_format=lambda x: f'{x:.{decimals}f}')


# ================================================================ data

# Figure 1: portfolio value in CHF and the VIX
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].plot(dataset['r'].cumsum(), color='tab:blue')
ax[0].set_ylabel('cumulative log return,\nCHF portfolio (%)')
ax[1].plot(dataset['vix'], color='tab:red', lw=0.8)
ax[1].axhline(config.STRESS_VIX, color='grey', ls='--', lw=0.8,
              label=f'stress threshold (VIX = {config.STRESS_VIX})')
ax[1].set_ylabel('VIX')
ax[1].legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(config.FIGURES / 'fig1_portfolio_and_vix.png', dpi=200)

# Table 1: descriptive statistics of the daily portfolio return
r = dataset['r']
desc = pd.Series({'mean (%)': r.mean(), 'standard deviation (%)': r.std(), 'skewness': r.skew(),
                  'excess kurtosis': r.kurt(), 'worst day (%)': r.min(), 'best day (%)': r.max()},
                 name='CHF portfolio')
save_table(desc.to_frame(), 'table1_descriptive.tex')
print(f'Table 1 ({len(r)} days)\n', desc.round(3).to_frame().to_string())

# ================================================================ H1 and H3 (5-day target)

# Figure 2: 5-day volatility forecasts around the COVID crash.
# Forecasts and target are average daily variances over days t..t+4; we plot their
# square root (a daily volatility in %).
window = fc5.loc['2020-01-01':'2020-06-30']
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(window.index, np.sqrt(window['y5']), color='lightgrey', lw=2, label='realised (days t to t+4)')
for m, c in [('GARCH', 'tab:orange'), ('HAR-X', 'tab:green'), ('LSTM', 'tab:blue')]:
    ax.plot(window.index, np.sqrt(window[m]), color=c, label=f'{m} forecast')
ax.set_ylabel('daily volatility (%)')
ax.set_title('5-day volatility: forecast at t-1 vs realised over days t to t+4, Jan-Jun 2020')
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(config.FIGURES / 'fig2_forecasts_2020.png', dpi=200)

# Figure 3: QLIKE by period type, 5-day target.
# The 15 Jan 2015 shock falls in "calm" days (VIX the day before was 21.5), so the calm
# panel shows the mean with and without the 5 targets that contain that day.
# Dots rather than bars: QLIKE without its constant has no natural zero.
names = ['all_5d', 'calm_5d', 'stress_5d', 'calm_5d_no_snb', 'all_5d_no_snb', 'all', 'all_no_snb']
loss = {k: pd.read_csv(config.RESULTS / f'loss_{k}.csv', index_col=0) for k in names}
dm = {k: pd.read_csv(config.RESULTS / f'dm_{k}.csv', index_col=0) for k in ['all_5d', 'all_5d_no_snb', 'all', 'all_no_snb']}

x = np.arange(len(MODELS))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
ax[0].scatter(x, loss['calm_5d']['QLIKE'], color='tab:blue', label='all calm days')
ax[0].scatter(x, loss['calm_5d_no_snb']['QLIKE'], facecolors='none', edgecolors='tab:blue',
              label='without 9-15 Jan 2015')
ax[0].legend(frameon=False, fontsize=8)
ax[1].scatter(x, loss['stress_5d']['QLIKE'], color='tab:red')
for a, title in zip(ax, ['calm days', 'stress days']):
    a.set_title(title); a.set_ylabel('mean QLIKE (lower is better)')
    a.set_xticks(x, MODELS, rotation=45)
    a.grid(axis='y', color='0.9')
fig.tight_layout()
fig.savefig(config.FIGURES / 'fig3_qlike_by_regime.png', dpi=200)

# Table 2: forecast losses for the 5-day target (all days) and the Diebold-Mariano p-value of LSTM against each model
table2 = loss['all_5d'].join(dm['all_5d'][['MSE p', 'QLIKE p']])
table2.columns = ['MSE', 'QLIKE', 'DM p (MSE)', 'DM p (QLIKE)']
save_table(table2, 'table2_vol_losses.tex')
print('\nTable 2\n', table2.round(4).to_string())

# Table 3: 5-day target split by calm and stress days, plus calm days without the 15 Jan 2015 targets
table3 = pd.concat({'calm': loss['calm_5d'], 'calm, without 9-15 Jan 2015': loss['calm_5d_no_snb'],
                    'stress': loss['stress_5d']}, axis=1)
save_table(table3, 'table3_calm_vs_stress.tex')
print('\nTable 3\n', table3.round(4).to_string())

# Table 5: robustness - QLIKE and Diebold-Mariano p-value (LSTM against each model)
# for the 5-day target without 9-15 Jan 2015, and for the 1-day target with and without 15 Jan 2015
parts = {'5-day, without 9-15 Jan 2015': 'all_5d_no_snb', '1-day, all days': 'all',
         '1-day, without 15 Jan 2015': 'all_no_snb'}
table5 = pd.concat({label: loss[k][['QLIKE']].join(dm[k][['QLIKE p']]).set_axis(['QLIKE', 'DM p'], axis=1)
                    for label, k in parts.items()}, axis=1)
save_table(table5, 'table5_robustness.tex')
print('\nTable 5\n', table5.round(4).to_string())

# Table 6: robustness - 5-day target without 2020 (all days and stress days):
# QLIKE and Diebold-Mariano p-values (LSTM against each model)
no2020 = {}
for label, k in [('all days without 2020', 'all_5d_no_2020'), ('stress days without 2020', 'stress_5d_no_2020')]:
    losses = pd.read_csv(config.RESULTS / f'loss_{k}.csv', index_col=0)
    tests = pd.read_csv(config.RESULTS / f'dm_{k}.csv', index_col=0)
    no2020[label] = losses[['QLIKE']].join(tests[['QLIKE p', 'MSE p']]).set_axis(['QLIKE', 'DM p (QLIKE)', 'DM p (MSE)'], axis=1)
table6 = pd.concat(no2020, axis=1)
save_table(table6, 'table6_without_2020.tex')
print('\nTable 6\n', table6.round(4).to_string())

# ================================================================ H2 - Value-at-Risk

# Table 4: VaR backtest. One row per distribution and model; for each VaR level the
# exceedance rate (%), the Kupiec p-value (right share?) and the Christoffersen
# p-value (no clusters?). The full table with all tests is in results/var_backtest.csv.
bt = pd.read_csv(config.RESULTS / 'var_backtest.csv')
blocks = {}
for level in config.VAR_LEVELS:
    sub = bt[bt['level'] == level].set_index(['dist', 'model'])
    blocks[f'{int(level * 100)}% VaR'] = sub[['exceedance rate (%)', 'Kupiec p', 'Christoffersen p']].set_axis(
        ['rate (%)', 'Kupiec p', 'Christ. p'], axis=1)
table4 = pd.concat(blocks, axis=1)
table4.index = table4.index.set_levels(['normal', 'Student-t'], level='dist')
save_table(table4, 'table4_var_backtest.tex')
print('\nTable 4\n', table4.round(3).to_string())

# Figure 4: exceedance rates against the target.
# The two distributions are shifted slightly left and right so the markers do not overlap.
x = np.arange(len(MODELS))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
for a, level in zip(ax, config.VAR_LEVELS):
    sub = bt[bt['level'] == level]
    for dist, label, marker, shift in [('normal', 'normal', 'o', -0.12), ('t', 'Student-t', 's', 0.12)]:
        s = sub[sub['dist'] == dist].set_index('model').loc[MODELS]
        a.scatter(x + shift, s['exceedance rate (%)'], marker=marker, label=label)
    target = 100 * (1 - level)
    a.axhline(target, color='k', ls='--', lw=0.8, label='target')
    a.set_ylim(min(a.get_ylim()[0], target - 0.2 * target), None)
    a.set_title(f'{int(level * 100)}% VaR'); a.set_ylabel('exceedance rate (%)')
    a.set_xticks(x, MODELS, rotation=45)
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(config.FIGURES / 'fig4_exceedance_rates.png', dpi=200)

# Figure 5: 99% Student-t VaR of GARCH and LSTM, with the days it was broken.
# Same degrees of freedom as stage 04: estimated on pre-2012 returns only.
dof = var.pre_sample_dof(dataset['r'])

fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, sharey=True)
for a, m in zip(ax, ['GARCH', 'LSTM']):
    v = var.var_from_variance(fc[m], 0.99, 't', dof)
    a.plot(fc['r'], color='lightgrey', lw=0.6, label='daily return')
    a.plot(-v, color='tab:blue', lw=0.8, label='-VaR')
    broken = -fc['r'] > v
    a.scatter(fc.index[broken], fc['r'][broken], color='tab:red', s=10, zorder=3, label='exceedance')
    a.set_title(f'{m}, 99% Student-t VaR: {int(broken.sum())} exceedances'); a.set_ylabel('return (%)')
ax[0].legend(frameon=False, ncol=3, loc='lower right', fontsize=8)
fig.tight_layout()
fig.savefig(config.FIGURES / 'fig5_var99.png', dpi=200)

print('\nsaved figures to', config.FIGURES, 'and tables to', config.TABLES)
