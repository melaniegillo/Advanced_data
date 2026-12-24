"""Stage 08 - Look-ahead check: does any model use future data?

A forecast for day D may only use information known at the close of day D-1.
To check this, we change the "future": every return and every VIX value from
day D onward is multiplied by 3 and 2. The features are rebuilt and every model
is refitted on the same window. If a model uses no future data, its forecasts
for the days up to and including D must not change at all. Its forecasts after
D should change (otherwise the check would prove nothing).

This is done for both targets and for two positions of D: the first test day
(this also tests that the last 4 training days are dropped for the 5-day
target) and the 11th test day. It refits each model only once per case.

Writes results/lookahead_check.csv. Stops with an error if any model fails.
Takes about one minute.
Run from the project folder:  python src/08_lookahead_check.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import config
import data
import features
import models
import portfolio

warnings.filterwarnings('ignore', category=ConvergenceWarning)

etfs, vix, usdchf = data.load_clean()
returns = portfolio.chf_portfolio_returns(etfs, usdchf)
original = features.build_dataset(returns, vix)

FIRST_TEST = 4000          # row of the first test day (in 2020-2021, well inside the sample)
STEP = 21                  # number of test days, as in the rolling forecasts

rows = []
for target in ['y5', 'y']:
    for offset in [0, 10]:
        day = original.index[FIRST_TEST + offset]

        # the same data, with the future changed from `day` onward
        changed_returns = returns.copy()
        changed_vix = vix.copy()
        changed_returns[changed_returns.index >= day] *= 3
        changed_vix[changed_vix.index >= day] *= 2
        changed = features.build_dataset(changed_returns, changed_vix)

        for name, model in models.MODELS.items():
            window = config.MODEL_SETTINGS[name]['window']
            forecasts = []
            for table in (original, changed):
                train = table.iloc[FIRST_TEST - window:FIRST_TEST]
                test = table.iloc[FIRST_TEST:FIRST_TEST + STEP]
                forecasts.append(pd.Series(np.asarray(model(train, test, target)), index=test.index))
            change = (forecasts[0] - forecasts[1]).abs()
            rows.append({
                'target': target, 'changed from': day.date(), 'model': name,
                'change up to that day': change[:day].max(),
                'change after': change[day:].iloc[1:].max(),
            })
            print(f'{target:3s} future changed from {day.date()}  {name:10s} '
                  f'change up to that day: {rows[-1]["change up to that day"]:.1e}', flush=True)

check = pd.DataFrame(rows)
check['passed'] = (check['change up to that day'] == 0) & (check['change after'] > 0)
check.to_csv(config.RESULTS / 'lookahead_check.csv', index=False)
print(check.to_string(index=False))

failed = check[~check['passed']]
if len(failed) > 0:
    raise SystemExit(f'look-ahead check FAILED for:\n{failed.to_string(index=False)}')
print(f'\nlook-ahead check passed: {len(check)} cases, no model uses future data')
