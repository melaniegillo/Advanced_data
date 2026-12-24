"""Stage 04 - Evaluation.

Three questions, one per hypothesis:
- H1 Does the LSTM have lower volatility forecast error (MSE, QLIKE) than the
  other models? Tested with Diebold-Mariano.
- H2 Is LSTM-based VaR closer to the nominal coverage at 95% and 99%? Kupiec,
  Christoffersen, exceedance rates.
- H3 Are the differences concentrated in stress periods? Losses are compared
  separately on calm and stress days (stress = VIX of the previous day above
  STRESS_VIX).

H1 and H3 use the 5-day target y5 (average squared return over days t to t+4).
The same tables for the 1-day target y are a robustness check. H2 uses the
1-day forecasts, because the VaR is a 1-day VaR.

Nothing is plotted here; tables are saved in results/ and drawn in stage 05.
Run from the project folder:  python src/04_evaluation.py
"""
import pandas as pd

import config
import evaluation as ev
import var

MODELS = list(config.MODEL_SETTINGS)
df = pd.read_csv(config.RESULTS / 'vol_forecasts.csv', index_col=0, parse_dates=True)      # 1-day target
df5 = pd.read_csv(config.RESULTS / 'vol_forecasts_5d.csv', index_col=0, parse_dates=True)  # 5-day target
for d in (df, df5):
    d['stress'] = d['vix_lag'] > config.STRESS_VIX
print(len(df5), 'out-of-sample days for the 5-day target,', df5['stress'].sum(), 'of them stress days')


def loss_table(data, target):
    """Average MSE and QLIKE of every model against the target column ('y' or 'y5')."""
    rows = {}
    for m in MODELS:
        rows[m] = {'MSE': ev.mse(data[target], data[m]).mean(),
                   'QLIKE': ev.qlike(data[target], data[m]).mean()}
    return pd.DataFrame(rows).T


def dm_vs_lstm(data, target):
    """Diebold-Mariano: LSTM against every other model (see evaluation.py).
    5 Newey-West lags: enough for the 5-day target, whose errors overlap over 4 days."""
    return ev.dm_vs_lstm(data, target, MODELS)


# ---- H1 - volatility forecast accuracy (5-day target)
losses_all_5d = loss_table(df5, 'y5')
dm_all_5d = dm_vs_lstm(df5, 'y5')
print('\nH1, 5-day target, all days')
print(losses_all_5d.round(4).join(dm_all_5d.round(3)).to_string())

# ---- H3 - calm days versus stress days (5-day target)
calm5, stress5 = df5[~df5['stress']], df5[df5['stress']]
losses_calm_5d, losses_stress_5d = loss_table(calm5, 'y5'), loss_table(stress5, 'y5')
dm_calm_5d, dm_stress_5d = dm_vs_lstm(calm5, 'y5'), dm_vs_lstm(stress5, 'y5')

# QLIKE of each model minus the QLIKE of the LSTM (positive = LSTM is better)
gap = pd.DataFrame({
    'calm': losses_calm_5d['QLIKE'] - losses_calm_5d.loc['LSTM', 'QLIKE'],
    'stress': losses_stress_5d['QLIKE'] - losses_stress_5d.loc['LSTM', 'QLIKE'],
}).drop('LSTM')
gap.columns = ['QLIKE gap to LSTM (calm)', 'QLIKE gap to LSTM (stress)']
print('\nH3, 5-day target')
print(gap.round(4).to_string())

# ---- Robustness 1 - without 15 January 2015
# On 15 Jan 2015 the Swiss National Bank dropped the EUR/CHF floor and the
# portfolio lost 16.8% in one day. Its squared return (about 283) is far larger
# than any other day. For the 5-day target, it enters the targets of the 5 days
# from 9 to 15 January, so those rows are dropped. For the 1-day target only that
# day is dropped. It counts as a calm day (VIX the day before was 21.5), so the
# stress-day results do not change.
SNB_DAY = pd.Timestamp('2015-01-15')
snb = df5.index.get_loc(SNB_DAY)
df5_no_snb = df5.drop(df5.index[snb - 4:snb + 1])     # the 5 targets that contain that day
df_no_snb = df.drop(SNB_DAY)
print('\nstress day?', df.loc[SNB_DAY, 'stress'], '| 5-day rows dropped:', list(df5.index[snb - 4:snb + 1].date))

losses_all_5d_no_snb = loss_table(df5_no_snb, 'y5')
dm_all_5d_no_snb = dm_vs_lstm(df5_no_snb, 'y5')
calm5_no_snb = df5_no_snb[~df5_no_snb['stress']]
losses_calm_5d_no_snb = loss_table(calm5_no_snb, 'y5')
dm_calm_5d_no_snb = dm_vs_lstm(calm5_no_snb, 'y5')
print('5-day target without 9-15 Jan 2015')
print(losses_all_5d_no_snb.round(4).join(dm_all_5d_no_snb.round(3)).to_string())

# ---- Robustness 2 - 1-day target, with and without 15 January 2015
losses_all, dm_all = loss_table(df, 'y'), dm_vs_lstm(df, 'y')
calm, stress = df[~df['stress']], df[df['stress']]
losses_calm, losses_stress = loss_table(calm, 'y'), loss_table(stress, 'y')
dm_calm, dm_stress = dm_vs_lstm(calm, 'y'), dm_vs_lstm(stress, 'y')

losses_all_no_snb, dm_all_no_snb = loss_table(df_no_snb, 'y'), dm_vs_lstm(df_no_snb, 'y')
calm_no_snb = df_no_snb[~df_no_snb['stress']]
losses_calm_no_snb, dm_calm_no_snb = loss_table(calm_no_snb, 'y'), dm_vs_lstm(calm_no_snb, 'y')
print('\n1-day target, all days')
print(losses_all.round(4).join(dm_all.round(3)).to_string())

# ---- Robustness 3 - 5-day target without 2020
# 2020 (the COVID crash) holds 154 of the 380 stress days. To see whether the
# results rest on that one crisis, H1 and H3 are repeated without 2020.
df5_no_2020 = df5[df5.index.year != 2020]
stress5_no_2020 = df5_no_2020[df5_no_2020['stress']]
print('\nstress days in 2020:', int(stress5['stress'][stress5.index.year == 2020].sum()))
losses_all_5d_no_2020, dm_all_5d_no_2020 = loss_table(df5_no_2020, 'y5'), dm_vs_lstm(df5_no_2020, 'y5')
losses_stress_5d_no_2020, dm_stress_5d_no_2020 = loss_table(stress5_no_2020, 'y5'), dm_vs_lstm(stress5_no_2020, 'y5')
print('5-day target without 2020, stress days')
print(losses_stress_5d_no_2020.round(4).join(dm_stress_5d_no_2020.round(3)).to_string())

# ---- H2 - Value-at-Risk backtests
# VaR is computed from each 1-day variance forecast, once with a normal and once
# with a Student-t distribution. The t degrees of freedom are estimated on
# returns before the out-of-sample period only.
all_returns = pd.read_csv(config.PROCESSED / 'dataset.csv', index_col=0, parse_dates=True)['r']
dof = var.pre_sample_dof(all_returns)
print('\nStudent-t degrees of freedom (pre-2012 returns):', round(dof, 2))

rows = []
for dist in ['normal', 't']:
    for level in config.VAR_LEVELS:
        for m in MODELS:
            v = var.var_from_variance(df[m], level, dist, dof)
            hits = ev.exceedances(df['r'], v)
            rows.append({
                'dist': dist, 'level': level, 'model': m,
                'exceedance rate (%)': 100 * hits.mean(),
                'target (%)': 100 * (1 - level),
                'Kupiec p': ev.kupiec_test(hits, level)[1],
                'Christoffersen p': ev.christoffersen_test(hits)[1],
                'cond. coverage p': ev.conditional_coverage_test(hits, level)[1],
                'quantile loss': ev.quantile_loss(df['r'], v, level).mean(),
                'exceedances stress days': int(hits[df['stress'].values].sum()),
                'exceedances calm days': int(hits[~df['stress'].values].sum()),
            })
var_results = pd.DataFrame(rows)
print(var_results.round(4).to_string())
# how many stress days are there? (needed to read the stress/calm exceedance counts)
print('stress days:', int(df['stress'].sum()), ' calm days:', int((~df['stress']).sum()))

# ---- save everything for stage 05
tables = {
    # main results: 5-day target
    'loss_all_5d': losses_all_5d, 'loss_calm_5d': losses_calm_5d, 'loss_stress_5d': losses_stress_5d,
    'dm_all_5d': dm_all_5d, 'dm_calm_5d': dm_calm_5d, 'dm_stress_5d': dm_stress_5d,
    'loss_all_5d_no_snb': losses_all_5d_no_snb, 'loss_calm_5d_no_snb': losses_calm_5d_no_snb,
    'dm_all_5d_no_snb': dm_all_5d_no_snb, 'dm_calm_5d_no_snb': dm_calm_5d_no_snb,
    'loss_all_5d_no_2020': losses_all_5d_no_2020, 'dm_all_5d_no_2020': dm_all_5d_no_2020,
    'loss_stress_5d_no_2020': losses_stress_5d_no_2020, 'dm_stress_5d_no_2020': dm_stress_5d_no_2020,
    # robustness: 1-day target
    'loss_all': losses_all, 'loss_calm': losses_calm, 'loss_stress': losses_stress,
    'dm_all': dm_all, 'dm_calm': dm_calm, 'dm_stress': dm_stress,
    'loss_all_no_snb': losses_all_no_snb, 'loss_calm_no_snb': losses_calm_no_snb,
    'dm_all_no_snb': dm_all_no_snb, 'dm_calm_no_snb': dm_calm_no_snb,
}
for name, table in tables.items():
    table.to_csv(config.RESULTS / f'{name}.csv')
var_results.to_csv(config.RESULTS / 'var_backtest.csv', index=False)
print('\nsaved', len(tables) + 1, 'tables to', config.RESULTS)
