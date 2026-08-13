import pandas as pd
import numpy as np


def calculate_log_returns(df, price_col="Adj Close", return_col="Return"):
    """
    Daily log return: r_t = ln(P_t / P_{t-1}).

    Log returns are used (instead of simple returns) because they are
    additive across time and pair naturally with the exponential
    Random Walk formulation used later: P_t = P_{t-1} * exp(r_t).

    Row 0 has no prior price, so it is NaN by construction. It is left
    as NaN here rather than filled -- MA50 and the rolling windows
    introduce their own leading NaNs anyway, so all of them get
    resolved together with a single dropna() once every indicator has
    been computed, instead of trimming the dataframe repeatedly.
    """
    df[return_col] = np.log(df[price_col] / df[price_col].shift(1))
    return df


def calculate_moving_average(df, price_col, window=20):
    """
    Simple Moving Average (SMA) of price over `window` trading days.
    Used as a trend filter, e.g. Price > MA20 -> short-term bullish.
    """
    df[f"MA{window}"] = df[price_col].rolling(window=window).mean()
    return df


def calculate_rolling_mean(df, return_col="Return", window=20):
    """
    Rolling estimate of mean daily return over `window` days.
    This becomes mu_t, the Monte Carlo drift parameter at time t.
    """
    df["Rolling_Mean"] = (
        df[return_col]
        .rolling(window=window)
        .mean()
    )

    return df


def calculate_rolling_volatility(df, return_col="Return", window=20):
    """
    Rolling estimate of daily volatility (std dev of returns) over
    `window` days. This becomes sigma_t, the Monte Carlo volatility
    parameter at time t.
    """
    df["Rolling_Volatility"] = (
        df[return_col]
        .rolling(window=window)
        .std()
    )

    return df


def calculate_vwap(df, window=20, high_col="High", low_col="Low",
                    close_col="Close", volume_col="Volume"):
    """
    Rolling VWAP approximation for daily OHLCV data.

    True VWAP is computed from intraday trades and resets every
    session; daily bars don't contain that information. This uses the
    standard daily proxy:

        Typical Price_t = (High_t + Low_t + Close_t) / 3
        VWAP_t = sum(Typical Price * Volume, last `window` days)
                 / sum(Volume, last `window` days)

    A ROLLING window is used rather than a cumulative sum since the
    start of the dataset. A since-inception cumulative VWAP over
    ~2,500 days would barely move after the first year or so and would
    be useless as an "is price currently elevated relative to recent
    trading" filter. The rolling window (same default as MA20 /
    Rolling_Mean / Rolling_Volatility) keeps it responsive to current
    conditions instead.
    """
    typical_price = (df[high_col] + df[low_col] + df[close_col]) / 3
    price_volume = typical_price * df[volume_col]

    rolling_pv = price_volume.rolling(window=window).sum()
    rolling_volume = df[volume_col].rolling(window=window).sum()

    df["VWAP"] = rolling_pv / rolling_volume
    return df
