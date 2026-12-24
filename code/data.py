"""Step 1: read the raw Excel exports and save them as clean CSV files.

The five files in data/raw/ were exported from the university's financial data
center (daily prices, 3 Jan 2005 to 31 Dec 2025). They are never edited by hand.
"""
import pandas as pd

import config


def read_price_export(path):
    """Read one ETF or VIX export and return the closing prices as a Series.

    The sheet starts with a few title lines. The real table starts on the row
    whose first cell is 'Exchange Date'. The date is in column 0 and the closing
    price in column 2.
    """
    sheet = pd.read_excel(path, header=None)

    # find the header row of the table
    is_header = sheet[0] == "Exchange Date"
    header_row = sheet.index[is_header][0]

    # keep only the rows below it, and only the date and close columns
    table = sheet.iloc[header_row + 1:, [0, 2]]
    table.columns = ["date", "close"]

    # turn text into dates and numbers; anything that fails becomes empty (NaN)
    table["date"] = pd.to_datetime(table["date"], errors="coerce")
    table["close"] = pd.to_numeric(table["close"], errors="coerce")

    # some holidays are listed with an empty price, drop them
    table = table.dropna()

    prices = table.set_index("date")["close"]
    return prices.sort_index()


def read_usdchf_export(path):
    """Read the USD/CHF export (Swiss francs per dollar, bid close).

    The first two rows are headers, then column 0 is the date and column 1 the rate.
    """
    sheet = pd.read_excel(path, header=None)
    table = sheet.iloc[2:, :2]
    table.columns = ["date", "close"]

    table["date"] = pd.to_datetime(table["date"])
    table["close"] = pd.to_numeric(table["close"])

    rates = table.set_index("date")["close"]
    return rates.sort_index()


def build_clean_files():
    """Read all five exports and save them as CSV files in data/clean/."""
    # the three ETFs go in one table, one column per ETF
    etfs = pd.DataFrame()
    for name in config.ETFS:
        path = config.RAW / f"{name.lower()}.xlsx"
        etfs[name] = read_price_export(path)

    # keep only the days on which all three ETFs traded
    etfs = etfs.dropna()

    vix = read_price_export(config.RAW / "vix.xlsx")
    usdchf = read_usdchf_export(config.RAW / "usdchf.xlsx")

    config.CLEAN.mkdir(parents=True, exist_ok=True)
    etfs.to_csv(config.CLEAN / "etf_prices_usd.csv")
    vix.rename("vix").to_csv(config.CLEAN / "vix.csv")
    usdchf.rename("usdchf").to_csv(config.CLEAN / "usdchf.csv")
    return etfs, vix, usdchf


def load_clean():
    """Read back the CSV files written by build_clean_files()."""
    etfs = pd.read_csv(config.CLEAN / "etf_prices_usd.csv", index_col=0, parse_dates=True)

    # these two files have a single column; take it out as a Series
    vix = pd.read_csv(config.CLEAN / "vix.csv", index_col=0, parse_dates=True)["vix"]
    usdchf = pd.read_csv(config.CLEAN / "usdchf.csv", index_col=0, parse_dates=True)["usdchf"]
    return etfs, vix, usdchf
