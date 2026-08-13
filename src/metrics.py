import numpy as np
import pandas as pd


def compute_daily_returns(portfolio_value):
    """
    Daily simple return of the portfolio value series:

        Daily_Return_t = Portfolio_Value_t / Portfolio_Value_{t-1} - 1

    Simple (not log) return -- unlike price returns in indicators.py,
    this is meant to read as a plain daily P&L percentage and feed
    directly into cumulative-return/drawdown arithmetic without an
    extra exp()/log() round trip. First entry is NaN (no prior value).
    """
    return portfolio_value.pct_change()


def compute_cumulative_return(portfolio_value, initial_capital):
    """
    Cumulative_Return_t = Portfolio_Value_t / Initial_Capital - 1

    Total return since the start of the backtest, at every point in
    time -- not just at the end.
    """
    return portfolio_value / initial_capital - 1


def compute_drawdown(portfolio_value):
    """
    Running_Peak_t = max(Portfolio_Value_0 .. Portfolio_Value_t)
    Drawdown_t     = (Portfolio_Value_t - Running_Peak_t) / Running_Peak_t

    Drawdown is <= 0 at every point by construction (today's value is
    compared against its own trailing maximum, which is >= today's
    value). Returns (running_peak, drawdown) as a pair of Series.
    """
    running_peak = portfolio_value.cummax()
    drawdown = (portfolio_value - running_peak) / running_peak
    return running_peak, drawdown


def summarize_performance(portfolio_value, initial_capital, dates=None, label="Strategy"):
    """
    Headline performance summary for a portfolio value series.

    Works for ANY portfolio value series indexed the same way -- the
    strategy's own equity curve, or a Buy & Hold equity curve (Phase 10)
    -- so the same function produces comparable numbers for both.

    Returns a dict with initial/final capital, net profit, total return,
    max drawdown (+ the date it occurred, if `dates` is given), and the
    full daily_returns / cumulative_return / drawdown series for
    plotting or further analysis.
    """
    daily_returns = compute_daily_returns(portfolio_value)
    cumulative_return = compute_cumulative_return(portfolio_value, initial_capital)
    running_peak, drawdown = compute_drawdown(portfolio_value)

    final_value = portfolio_value.iloc[-1]
    max_drawdown = drawdown.min()

    max_drawdown_date = None
    if dates is not None and pd.notna(max_drawdown):
        max_drawdown_date = dates.loc[drawdown.idxmin()]

    return {
        "label": label,
        "initial_capital": initial_capital,
        "final_value": final_value,
        "net_profit": final_value - initial_capital,
        "total_return": final_value / initial_capital - 1,
        "max_drawdown": max_drawdown,
        "max_drawdown_date": max_drawdown_date,
        "daily_returns": daily_returns,
        "cumulative_return": cumulative_return,
        "running_peak": running_peak,
        "drawdown": drawdown,
    }
