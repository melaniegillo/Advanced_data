"""Settings shared by all stages. Change things here, not inside the stage scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"          # Excel exports, never edited
CLEAN = ROOT / "data" / "clean"      # the same data as clean CSV files
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

# --- data ---
ETFS = ["SPY", "IEF", "GLD"]  # equities, US treasuries, gold (all quoted in USD)

# portfolio: fixed weights, rebalanced every day
WEIGHTS = {"SPY": 0.5, "IEF": 0.3, "GLD": 0.2}

# --- forecasting ---
# targets: "y" = squared return of day t, "y5" = average squared return of days t..t+4.
# The number is how many days of returns the target covers.
HORIZON = {"y": 1, "y5": 5}
OOS_START = "2012-01-01"      # everything before this is only used for training
# window = number of past days used to fit, refit_every = days between refits
MODEL_SETTINGS = {
    "GARCH":     {"window": 1500, "refit_every": 21},
    "GJR-GARCH": {"window": 1500, "refit_every": 21},
    "HAR":       {"window": 1000, "refit_every": 21},
    "HAR-X":     {"window": 1000, "refit_every": 21},
    "GPR":       {"window": 500,  "refit_every": 21},
    "LSTM":      {"window": 1000, "refit_every": 21},
}
LSTM_SEQ_LEN = 22             # one trading month of history per prediction
LSTM_HIDDEN = 16
LSTM_EPOCHS = 30
LSTM_SEEDS = [0, 1, 2]        # forecasts are averaged over these random seeds

# --- risk ---
VAR_LEVELS = [0.95, 0.99]
STRESS_VIX = 25               # "stress" day = VIX of the previous day is above this
