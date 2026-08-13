import numpy as np
import pandas as pd


def run_backtest(df, signal_col="Signal", mark_price_col="Adj Close",
                  execution_price_col="Adj Open",
                  initial_capital=100000.0, transaction_cost_pct=0.0):
    """
    Chronological single-stock backtest with NEXT-DAY execution.

    Why next-day execution: Signal_t (src/signals.py) is only knowable
    after day t's close -- it's built from Prob_Up_t, MA_t, VWAP_t, all
    of which use day t's own price. Executing at day t's own close would
    mean acting on information before it existed. So a signal generated
    at day t is executed on day t+1, at Adj Open -- the first tradable
    price after the signal became known (using Adj Close instead would
    add an extra, unjustified day of delay).

    Trading rule (matches the spec exactly, no extra behavior):
      BUY  while flat     -> enter a full position: spend as much cash
                              as possible on whole shares at the
                              execution price.
      SELL while holding  -> exit the entire position at the execution
                              price.
      HOLD, or BUY while already holding, or SELL while already flat
                           -> no action.

    No leverage, no shorting: shares >= 0 and cash >= 0 always.
    transaction_cost_pct is a fraction of trade value (0.001 = 0.1%),
    applied on both buys and sells; default 0.0 means "off", per the
    spec's "no transaction costs initially, but design so they can be
    added later."

    Parameters
    ----------
    df : DataFrame with Date, Signal, mark_price_col, execution_price_col.
    signal_col : column holding "BUY"/"SELL"/"HOLD" (see signals.py).
    mark_price_col : price used to value EXISTING holdings each day
        (today's own close -- known by the time we report today's
        portfolio value, no look-ahead).
    execution_price_col : price used to execute a NEW trade, taken from
        the day the trade actually executes (t+1's open).
    initial_capital : starting cash.
    transaction_cost_pct : fraction of trade value charged on execution.

    Returns
    -------
    DataFrame, same index as df, with columns:
        Cash, Shares, Holdings_Value, Portfolio_Value,
        Trade ("BUY"/"SELL"/""), Trade_Price
    """
    n = len(df)
    signals = df[signal_col].to_numpy()
    mark_prices = df[mark_price_col].to_numpy(dtype=float)
    exec_prices = df[execution_price_col].to_numpy(dtype=float)

    cash = initial_capital
    shares = 0
    pending_signal = None  # yesterday's signal, executed at today's open

    cash_hist = np.empty(n)
    shares_hist = np.empty(n, dtype=int)
    holdings_value_hist = np.empty(n)
    portfolio_value_hist = np.empty(n)
    trade_hist = np.full(n, "", dtype=object)
    trade_price_hist = np.full(n, np.nan)

    for i in range(n):
        price_today = exec_prices[i]

        if pending_signal == "BUY" and shares == 0 and not np.isnan(price_today):
            cost_per_share = price_today * (1 + transaction_cost_pct)
            shares_to_buy = int(cash // cost_per_share)
            if shares_to_buy > 0:
                cash -= shares_to_buy * cost_per_share
                shares += shares_to_buy
                trade_hist[i] = "BUY"
                trade_price_hist[i] = price_today

        elif pending_signal == "SELL" and shares > 0 and not np.isnan(price_today):
            proceeds_per_share = price_today * (1 - transaction_cost_pct)
            cash += shares * proceeds_per_share
            trade_hist[i] = "SELL"
            trade_price_hist[i] = price_today
            shares = 0

        holdings_value = shares * mark_prices[i]
        cash_hist[i] = cash
        shares_hist[i] = shares
        holdings_value_hist[i] = holdings_value
        portfolio_value_hist[i] = cash + holdings_value

        today_signal = signals[i]
        pending_signal = today_signal if pd.notna(today_signal) else None

    return pd.DataFrame({
        "Cash": cash_hist,
        "Shares": shares_hist,
        "Holdings_Value": holdings_value_hist,
        "Portfolio_Value": portfolio_value_hist,
        "Trade": trade_hist,
        "Trade_Price": trade_price_hist,
    }, index=df.index)


def run_buy_and_hold(df, mark_price_col="Adj Close",
                      execution_price_col="Adj Open",
                      initial_capital=100000.0):
    """
    Benchmark (Section 16): buy as many whole shares as possible on the
    FIRST row of df, at that row's execution price -- same execution-price
    convention as run_backtest's own entries, for a like-for-like
    comparison -- and simply hold for the rest of the dataset. No further
    trades, ever.

    This starts on day 0 of the WHOLE dataset, not the first day the
    strategy has enough warmed-up indicators to trade. That's deliberate:
    an investor choosing on day 1 between "buy and hold this stock" and
    "run this strategy" faces exactly that asymmetry -- Buy & Hold is
    fully invested from day 1, while the strategy necessarily sits in
    cash during its own indicator warm-up. That's a real cost of running
    the strategy, not a quirk to normalize away by starting the
    benchmark later.

    Returns a DataFrame, same index as df, with columns:
        Cash, Shares, Holdings_Value, Portfolio_Value
    """
    mark_prices = df[mark_price_col].to_numpy(dtype=float)
    entry_price = float(df[execution_price_col].iloc[0])

    shares = int(initial_capital // entry_price)
    cash = initial_capital - shares * entry_price

    holdings_value = shares * mark_prices
    portfolio_value = cash + holdings_value

    return pd.DataFrame({
        "Cash": cash,
        "Shares": shares,
        "Holdings_Value": holdings_value,
        "Portfolio_Value": portfolio_value,
    }, index=df.index)
