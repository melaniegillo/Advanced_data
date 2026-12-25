# Portfolio Risk Forecasting: LSTM vs Classical Models

A Python project that compares a deep-learning model (LSTM) with five classical and machine-learning
models for forecasting the volatility and the one-day Value-at-Risk (VaR) of a portfolio held by a
Swiss investor.

## Research Question

Does an LSTM forecast the volatility and the Value-at-Risk of a CHF-denominated multi-asset portfolio
(50% SPY, 30% IEF, 20% GLD, rebalanced daily) better than GARCH and linear (HAR) models?

- **H1** The LSTM has a lower out-of-sample volatility forecast error (MSE, QLIKE).
- **H2** LSTM-based VaR has coverage closer to the nominal 95% / 99%.
- **H3** Any advantage of the LSTM is concentrated in high-volatility periods.

**Short answer:** none of the three hypotheses is supported. For the 5-day target, GARCH forecasts
significantly better than the LSTM on QLIKE, and this holds without 2020, with other LSTM seeds and with
more lags. See the paper for the details.

## Project Overview

Six models produce rolling out-of-sample forecasts from 2012 to 2025:

- **GARCH(1,1)**: variance reacts to yesterday's shock and slowly returns to normal (Student-t errors)
- **GJR-GARCH**: the same, but bad news raises variance more than good news
- **HAR**: linear regression on the average squared return of the last day, week and month
- **HAR-X**: HAR plus the lagged VIX
- **Gaussian process (GPR)**: a non-linear version of HAR-X
- **LSTM**: a neural network that reads the last 22 days of squared returns and VIX

All models are evaluated with:

- **MSE and QLIKE** losses, and the **Diebold–Mariano** test (LSTM against each model)
- **Kupiec** (right share of breaches?) and **Christoffersen** (do breaches cluster?) VaR backtests
- the same comparisons on **calm vs stressed days** (stressed = VIX above 25 the day before)
- robustness checks: without the 15 January 2015 franc shock, without 2020, other LSTM random seeds,
  other numbers of lags in the test

### Key Feature: No Look-Ahead

A forecast for day t only uses information known at the close of day t−1:

- every input, including the VIX, is lagged by one day;
- the GPR and LSTM inputs are standardised with the training window's mean and standard deviation only;
- for the 5-day target, the last 4 days of each training window are not used for fitting, because their
  target contains returns from the test period.

## Installation

**Prerequisites:** Python 3.10 or newer (the results were produced with Python 3.14) and `pip`.

```
pip install -r requirements.txt
```

## Usage

### Run the complete analysis

```
python main.py
```

This runs the eight stages in `code/` in order, each in a fresh Python process, and stops at the first
stage that fails. Other options:

```
python main.py --list        # show the stages
python main.py --from 04     # rerun stage 04 and everything after it
python main.py --only 05     # run one stage
python code/04_evaluation.py # run a stage directly
```

**Running time:** about 35 minutes on a laptop CPU. No GPU, and nothing beyond the provided workspace, is
needed.

### Pipeline

| Stage | Does | Writes |
|---|---|---|
| `code/01_load_data.py` | read the Excel exports, clean them | `data/clean/` |
| `code/02_prepare_data.py` | CHF portfolio return, targets, lagged features | `data/processed/dataset.csv` |
| `code/03_volatility_forecasts.py` | rolling forecasts of all six models, 5-day and 1-day targets | `results/vol_forecasts_5d.csv`, `results/vol_forecasts.csv` |
| `code/04_evaluation.py` | losses, Diebold–Mariano tests, calm vs stress, VaR backtests, robustness | `results/loss_*.csv`, `results/dm_*.csv`, `results/var_backtest.csv` |
| `code/05_figures_and_tables.py` | every figure, and the tables `table1` to `table6` | `figures/`, `tables/` |
| `code/06_lstm_seed_check.py` | retrains the LSTM with other random seeds | `results/seed_check.csv`, `tables/table7_seed_check.tex` |
| `code/07_lag_check.py` | Diebold–Mariano tests with 10 and 21 lags | `results/lag_check.csv`, `tables/table8_lag_check.tex` |
| `code/08_lookahead_check.py` | checks that no model uses future data | `results/lookahead_check.csv` |

## Project Structure

```
.
├── README.md                    # This file
├── requirements.txt             # Packages needed to run the code
├── main.py                      # Runs the eight stages in order
├── paper.pdf                    # The research paper
├── Recording.mov                # The presentation
├── tools_declaration.md         # Declaration of AI tools
│
├── data/
│   ├── raw/                     # Excel exports from CEDIF, unchanged
│   ├── clean/                   # The same data as clean CSV files (stage 01)
│   └── processed/dataset.csv    # Portfolio return, targets and features (stage 02)
│
├── code/
│   ├── 01_load_data.py ... 08_lookahead_check.py   # one stage each
│   ├── config.py                # Every setting: paths, weights, windows, seeds, thresholds
│   ├── data.py                  # Reading the Excel exports
│   ├── portfolio.py             # CHF portfolio return
│   ├── features.py              # Targets and lagged features
│   ├── models.py                # The six models and the rolling forecast
│   ├── evaluation.py            # Losses, Diebold–Mariano, Kupiec, Christoffersen
│   └── var.py                   # From a variance forecast to a VaR
│
├── results/                     # CSV outputs of stages 03–08
├── figures/                     # Figures (stage 05)
```

## Models Explained

### What is forecast

Only daily closing prices are available (no daily high or low), so realised variance is built from
daily returns `r` (in %):

```
5-day target (H1, H3):  y5(t) = mean of r² over days t, t+1, ..., t+4
1-day target (H2):      y(t)  = r(t)²
```

Both are forecast at the close of day t−1. The 5-day target is much less noisy; the 1-day target is
needed for the one-day VaR and is used as a robustness check.

### Rolling estimation

Each model is fitted on its most recent window (1500 days for GARCH, 1000 for HAR and the LSTM, 500 for
GPR), forecasts the next 21 trading days, and is then refitted. Settings are in `code/config.py`; they
were not tuned.

### The models

1. **GARCH(1,1)**: `h(t) = ω + α·r(t−1)² + β·h(t−1)`, Student-t errors, zero mean. For the 5-day target,
   the average of the 1- to 5-day-ahead forecasts.
2. **GJR-GARCH**: adds `γ·r(t−1)²` when `r(t−1) < 0`.
3. **HAR**: least-squares regression of the target on the daily, weekly and monthly average of `r²`.
4. **HAR-X**: HAR plus `VIX²/252`, the VIX as a daily variance.
5. **GPR**: the HAR-X inputs and the target in logs; squared-exponential kernel with one length scale
   per input, plus noise.
6. **LSTM**: one layer of 16 units reads 22 days of (log squared return, log VIX variance), outputs the
   log variance, is trained with the QLIKE loss (Adam, 30 epochs); the forecast is the average of three
   networks with seeds 0, 1, 2.

## Evaluation Methodology

### Forecast losses

```
MSE   = (y − h)²
QLIKE = log(h) + y / h          (constant dropped, so it can be negative)
```

Lower is better. QLIKE penalises under-forecasting risk more than over-forecasting it.

### Diebold–Mariano test

Tests whether the LSTM and another model have the same average loss, with a Newey–West variance
(5 lags; 10 and 21 in stage 07). A negative statistic means the LSTM is better; p < 0.05 means the
difference is significant.

### VaR backtests

`VaR(t) = z · sqrt(h(t))`, with `z` from a normal or a Student-t distribution (degrees of freedom
estimated on pre-2012 returns only).

- **Kupiec test**: is the breach rate equal to 5% / 1%? p < 0.05 rejects the model.
- **Christoffersen test**: are breaches more likely right after a breach? p < 0.05 means they cluster.

## Results Interpretation

After running `main.py`, the main outputs are:

| Question | Where to look |
|---|---|
| Is the LSTM more accurate? (H1) | `tables/table2_vol_losses.tex`, `results/loss_all_5d.csv`, `results/dm_all_5d.csv` |
| Calm vs stressed days? (H3) | `tables/table3_calm_vs_stress.tex`, `figures/fig3_qlike_by_regime.png` |
| Is the VaR well calibrated? (H2) | `tables/table4_var_backtest.tex`, `figures/fig4_exceedance_rates.png`, `figures/fig5_var99.png` |
| Do the results survive? | `tables/table5_robustness.tex` to `tables/table8_lag_check.tex` |

The numbers in the paper differ from the file names:

| In the paper | File |
|---|---|
| Figure 1 | `figures/fig1_portfolio_and_vix.png` |
| Figure 2 | `figures/fig2_forecasts_2020.png` |
| Figure 3 | `figures/fig5_var99.png` |
| Table 1 | `tables/table2_vol_losses.tex` |
| Table 2 | `tables/table3_calm_vs_stress.tex` |
| Table 3 | `tables/table4_var_backtest.tex` |
| Table 4 | `tables/table5_robustness.tex` |
| Table 5 | `tables/table6_without_2020.tex` |
| Table 6 | `tables/table8_lag_check.tex` |

The other figures and tables are extra output.

Main findings:

- **H1 not supported.** GARCH has a significantly lower QLIKE than the LSTM (p = 0.005), robust to
  removing 2020, other LSTM seeds and more lags. HAR-X's lower MSE is not robust.
- **H3 not supported.** The LSTM's losses are higher on stressed days, but this rests mostly on 2020 and
  is not significant without it.
- **H2 not supported.** The LSTM's VaR breaches cluster; with Student-t quantiles, only GARCH, GJR-GARCH
  and the Gaussian process pass both tests at 99%.

## Checks

The project has no unit-test suite; instead, three stages check the results themselves:

- **Stage 08, look-ahead check.** Changes every return and VIX value from a given day onward, rebuilds
  the features and refits all six models. Forecasts up to that day must not change, and later ones must.
  It runs 24 cases (6 models × 2 targets × 2 days) and stops with an error if any fails.
- **Stage 06, seed check.** Retrains the LSTM with seeds 3, 4, 5 and 6, 7, 8. Its forecasts move by
  about 10% on a typical day, but every main conclusion holds.
- **Stage 07, lag check.** Repeats the Diebold–Mariano tests with 10 and 21 lags.

Stages 01 and 02 also check the data (no missing values, no duplicate dates, positive prices).

## Data

Daily data, 3 January 2005 to 31 December 2025.

**Source:** CEDIF

| File | Series |
|---|---|
| `spy.xlsx`, `ief.xlsx`, `gld.xlsx` | SPY, IEF, GLD close price (USD) |
| `vix.xlsx` | VIX close |
| `usdchf.xlsx` | USD/CHF close, Swiss francs per dollar (bid) |

**Cleaning:** SPY and GLD list 73 holidays each with an empty price; these rows are dropped. Only days on
which all three ETFs traded are kept (5,283 days). No FX or VIX value is missing on those days. The first
23 days are lost to the first return and the 22-day averages, leaving 5,260 days from 4 February 2005.

**Limitation:** the ETF prices are not adjusted for dividends, so returns are price returns.

## Dependencies

Listed in `requirements.txt`:

- `numpy`, `pandas`: data handling
- `scipy`: distributions and statistical tests
- `scikit-learn`: Gaussian process
- `arch`: GARCH and GJR-GARCH
- `torch`: LSTM
- `matplotlib`: figures
- `openpyxl`: reading the Excel exports

## AI Usage

AI tools were used in this project.

- **Claude Code (Anthropic)** wrote and reorganised the Python code from my instructions, suggested the
  5-day target, the robustness checks and the look-ahead test, designed the figures and tables, and
  drafted text for the paper and this README.
- **GitHub Copilot** gave code completion suggestions while editing.

I chose the research question and the models, obtained the data, checked the results and reviewed the code.
