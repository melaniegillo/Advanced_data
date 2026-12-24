"""The six volatility models.

Every model is a function with the same shape:

    forecast = model(train, test, target)

`train` is the table of past days used to fit the model and `test` is the table
of days to forecast. `target` is "y" (squared return of day t) or "y5" (average
squared return of days t to t+4). The result is one forecast per test day.
The forecast for day t only uses information known at the close of day t-1,
because all the input columns in the table are already lagged (see features.py).
"""
import numpy as np
import pandas as pd
import torch
from arch import arch_model
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

import config

SMALL = 1e-4          # added before taking logs, in case a return is exactly 0
LOG_CHI2_BIAS = 1.27  # log(r^2) is on average 1.27 too low if returns are normal


def rows_with_known_target(train, target):
    """The training rows whose target is fully known before the first test day.

    The 5-day target of day j uses the returns of days j to j+4. For the last
    4 training days, some of these returns fall in the test period, so using
    those rows to fit a model would be look-ahead. We drop them.
    """
    horizon = config.HORIZON[target]
    return train.iloc[:len(train) - (horizon - 1)]


# ---------------------------------------------------------------- GARCH

def garch_forecast(train, test, target="y", asymmetric=False):
    """GARCH(1,1) with Student-t errors and a mean of zero.
    With asymmetric=True it becomes GJR-GARCH (bad news raises variance more).
    GARCH only uses returns (not the target column), so it can use every training day."""
    if asymmetric:
        o = 1     # number of asymmetric terms
    else:
        o = 0

    # 1. estimate the parameters on the training days
    model = arch_model(train["r"], mean="Zero", p=1, o=o, q=1, dist="t")
    fit = model.fit(disp="off")

    # 2. run the model with these fixed parameters over train + test.
    #    The variance of day t is computed from returns up to day t-1,
    #    so this gives a proper one-day-ahead forecast for every test day.
    all_returns = np.concatenate([train["r"].values, test["r"].values])
    fixed_model = arch_model(all_returns, mean="Zero", p=1, o=o, q=1, dist="t")
    result = fixed_model.fix(fit.params)

    horizon = config.HORIZON[target]
    if horizon == 1:
        # 3. keep only the test days
        volatility = result.conditional_volatility[len(train):]
        return volatility ** 2

    # 3'. for a multi-day target: at the close of each day t-1, forecast the
    #     variance of days t, ..., t+horizon-1 and take the average
    forecast = result.forecast(horizon=horizon, start=len(train) - 1, reindex=False)
    variances = forecast.variance.values[:len(test)]
    return variances.mean(axis=1)


def gjr_garch_forecast(train, test, target="y"):
    return garch_forecast(train, test, target, asymmetric=True)


# ---------------------------------------------------------------- HAR

def har_forecast(train, test, target="y", use_vix=False):
    """HAR: linear regression of the target on the average squared return of
    yesterday, last week and last month.
    With use_vix=True the lagged VIX is added as a fourth input (HAR-X)."""
    columns = ["rv_d", "rv_w", "rv_m"]
    if use_vix:
        columns.append("vix_var")

    fit_rows = rows_with_known_target(train, target)

    # add a column of ones for the intercept
    x_train = np.column_stack([np.ones(len(fit_rows)), fit_rows[columns].values])
    x_test = np.column_stack([np.ones(len(test)), test[columns].values])

    # ordinary least squares
    beta = np.linalg.lstsq(x_train, fit_rows[target].values, rcond=None)[0]
    forecast = x_test @ beta

    # a linear model can predict a negative variance. If it does, use the
    # lowest monthly variance seen in the training window instead.
    lowest = train["rv_m"].min()
    return np.maximum(forecast, lowest)


def har_x_forecast(train, test, target="y"):
    return har_forecast(train, test, target, use_vix=True)


# ---------------------------------------------------------------- helper

def log_and_standardise(train_values, test_values):
    """Take logs, then rescale each column to mean 0 and standard deviation 1.
    The mean and standard deviation come from the training data only."""
    log_train = np.log(train_values + SMALL)
    log_test = np.log(test_values + SMALL)

    mean = log_train.mean(axis=0)
    std = log_train.std(axis=0)
    return (log_train - mean) / std, (log_test - mean) / std


# ---------------------------------------------------------------- GPR

def gpr_forecast(train, test, target="y"):
    """Gaussian process regression of the log target on the HAR-X inputs (in logs)."""
    columns = ["rv_d", "rv_w", "rv_m", "vix_var"]
    fit_rows = rows_with_known_target(train, target)
    x_train, x_test = log_and_standardise(fit_rows[columns].values, test[columns].values)

    # target in logs, corrected for its average downward bias. (The bias constant
    # does not change the final forecast, because of the rescaling below.)
    y_train = np.log(fit_rows[target].values + SMALL) + LOG_CHI2_BIAS

    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(4)) + WhiteKernel(1.0)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0)
    gp.fit(x_train, y_train)

    # exp(average of log) is smaller than the average itself, so we rescale the
    # forecasts until they match the average target in the training window
    fitted_train = np.exp(gp.predict(x_train))
    scale = np.mean(fit_rows[target].values / fitted_train)

    forecast = scale * np.exp(gp.predict(x_test))
    return np.maximum(forecast, 1e-3)


# ---------------------------------------------------------------- LSTM

class Net(torch.nn.Module):
    """One LSTM layer, then a linear layer that outputs the log variance."""

    def __init__(self, hidden):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        lstm_output, _ = self.lstm(x)
        last_day = lstm_output[:, -1]          # only the output after the last day
        return self.out(last_day).squeeze(-1)


def make_sequences(x, length):
    """Cut a table of n rows into all n - length + 1 blocks of `length`
    consecutive rows. Each block is one input for the LSTM."""
    blocks = []
    for start in range(len(x) - length + 1):
        blocks.append(x[start:start + length])
    return np.stack(blocks)


def lstm_inputs(train, test, target="y"):
    """Prepare the LSTM inputs: logs, standardised, cut into sequences of
    LSTM_SEQ_LEN days. Returns training sequences, their targets, test sequences."""
    length = config.LSTM_SEQ_LEN
    columns = ["rv_d", "vix_var"]

    # The first test days need the last (length - 1) training days as history,
    # so we put those in front of the test days.
    history = train[columns].values[-(length - 1):]
    test_with_history = np.concatenate([history, test[columns].values])

    x_train, x_test = log_and_standardise(train[columns].values, test_with_history)

    x_train = make_sequences(x_train, length)
    x_test = make_sequences(x_test, length)

    # each training sequence is matched with the target of its last day
    y_train = train[target].values[length - 1:]

    # drop the last sequences whose target is not yet known (see rows_with_known_target)
    n_known = len(y_train) - (config.HORIZON[target] - 1)
    x_train, y_train = x_train[:n_known], y_train[:n_known]

    x_train = torch.tensor(x_train, dtype=torch.float32)
    x_test = torch.tensor(x_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    return x_train, y_train, x_test


def train_net(x_train, y_train, mean_variance, seed):
    """Train one network. The loss is QLIKE and the network predicts the log of
    the variance, so the variance forecast exp(output) is always positive."""
    torch.manual_seed(seed)
    net = Net(config.LSTM_HIDDEN)

    # start the network at the average variance, so training starts close
    torch.nn.init.constant_(net.out.bias, float(np.log(mean_variance)))
    optimiser = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)

    for epoch in range(config.LSTM_EPOCHS):
        # go through the training data in a random order, 128 sequences at a time
        shuffled = torch.randperm(len(x_train))
        for batch in shuffled.split(128):
            log_var = net(x_train[batch]).clamp(-8, 8)   # clamp avoids overflow
            loss = (log_var + y_train[batch] * torch.exp(-log_var)).mean()  # QLIKE

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return net


def lstm_forecast(train, test, target="y", seeds=None):
    """LSTM that looks at the last 22 days of (squared return, VIX variance).
    We train one network per seed and average their forecasts. The seeds are
    config.LSTM_SEEDS unless others are given (stage 06 uses this)."""
    if seeds is None:
        seeds = config.LSTM_SEEDS
    x_train, y_train, x_test = lstm_inputs(train, test, target)
    mean_variance = rows_with_known_target(train, target)[target].mean()

    forecasts = []
    for seed in seeds:
        net = train_net(x_train, y_train, mean_variance, seed)
        with torch.no_grad():
            log_var = net(x_test).clamp(-8, 8)
        forecasts.append(torch.exp(log_var).numpy())

    average = np.mean(forecasts, axis=0)
    return np.maximum(average, 1e-3)


# ---------------------------------------------------------------- rolling window

MODELS = {
    "GARCH": garch_forecast,
    "GJR-GARCH": gjr_garch_forecast,
    "HAR": har_forecast,
    "HAR-X": har_x_forecast,
    "GPR": gpr_forecast,
    "LSTM": lstm_forecast,
}


def rolling_forecast(name, data, target="y", **options):
    """Out-of-sample forecasts of one model for one target ("y" or "y5").

    Starting at OOS_START, we fit the model on the last `window` days, forecast
    the next `refit_every` days, then move forward and fit again. Extra
    `options` are passed to the model, e.g. seeds=[3, 4, 5] for the LSTM.
    """
    model = MODELS[name]
    window = config.MODEL_SETTINGS[name]["window"]
    step = config.MODEL_SETTINGS[name]["refit_every"]
    first_test_day = data.index.searchsorted(config.OOS_START)

    pieces = []
    for i in range(first_test_day, len(data), step):
        start = max(0, i - window)
        train = data.iloc[start:i]
        test = data.iloc[i:i + step]
        pieces.append(model(train, test, target, **options))

    forecasts = np.concatenate(pieces)
    return pd.Series(forecasts, index=data.index[first_test_day:], name=name)
