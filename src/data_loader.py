import pandas as pd


def load_stock_data(path, date_col="Date", date_format="%Y-%m-%d"):
    """
    Load a single stock's OHLCV data from CSV and prepare it for analysis.

    Expected columns: Date, Open, High, Low, Close, Adj Close, Volume.
    Any CSV with this schema works -- the ticker itself is never
    referenced in code, only the column names.

    Steps:
    1. Read CSV.
    2. Parse Date column to datetime.
    3. Sort chronologically (oldest -> newest) and reset the index,
       since every rolling/backtest calculation downstream assumes
       row order == chronological order.
    """
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col], format=date_format)
    df = df.sort_values(date_col).reset_index(drop=True)
    return df


def adjust_ohlc(df, open_col="Open", high_col="High", low_col="Low",
                 close_col="Close", adj_close_col="Adj Close"):
    """
    Put Open/High/Low on the same adjusted-price basis as Adj Close.

    Data providers typically give raw Open/High/Low/Close plus a single
    back-adjusted Adj Close (adjusted for dividends/splits). Adj Close
    equals Close only on the most recent row; further back in history
    Adj Close < Close, by a growing factor. If Open/High/Low are left
    raw while everything else (returns, MAs) uses Adj Close, indicators
    built from them -- like VWAP's Typical Price, or next-day trade
    execution using Open -- end up several price-units off from the
    adjusted price series, worse the further back in time you go.

    This applies each day's adjustment factor (Adj Close / Close) to
    Open, High and Low as well, producing "Adj Open" / "Adj High" /
    "Adj Low" so VWAP and backtest execution prices can be computed on
    a fully adjusted basis, consistent with Adj Close.
    """
    factor = df[adj_close_col] / df[close_col]
    df["Adj Open"] = df[open_col] * factor
    df["Adj High"] = df[high_col] * factor
    df["Adj Low"] = df[low_col] * factor
    return df
