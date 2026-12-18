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


TRADING_DAYS_PER_YEAR = 252


def compute_cagr(portfolio_value, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Compound annual growth rate over the whole series:

        CAGR = (V_end / V_start) ** (periods_per_year / n_periods) - 1

    n_periods is the number of daily steps (len - 1), so a 2,519-row
    series is 2,518 / 252 ~= 9.99 years.
    """
    n_periods = len(portfolio_value) - 1
    if n_periods <= 0:
        return np.nan
    growth = portfolio_value.iloc[-1] / portfolio_value.iloc[0]
    return growth ** (periods_per_year / n_periods) - 1


def compute_annualized_volatility(daily_returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Sample std of daily simple returns, scaled by sqrt(periods_per_year)."""
    return daily_returns.dropna().std() * np.sqrt(periods_per_year)


def compute_sharpe_ratio(daily_returns, risk_free_rate=0.0,
                         periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualised Sharpe ratio:

        Sharpe = mean(r_t - rf_daily) / std(r_t - rf_daily) * sqrt(periods_per_year)

    risk_free_rate is an ANNUAL rate (0.0 by default), converted to a
    daily rate by dividing by periods_per_year.
    """
    excess = daily_returns.dropna() - risk_free_rate / periods_per_year
    std = excess.std()
    if not std or np.isnan(std):
        return np.nan
    return excess.mean() / std * np.sqrt(periods_per_year)


def compute_sortino_ratio(daily_returns, risk_free_rate=0.0,
                          periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Annualised Sortino ratio. Same numerator as Sharpe; the denominator is
    the downside deviation, sqrt(mean(min(r_t - rf_daily, 0)^2)), taken over
    ALL days (not just losing days), so it is directly comparable to Sharpe.
    """
    excess = daily_returns.dropna() - risk_free_rate / periods_per_year
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    if not downside or np.isnan(downside):
        return np.nan
    return excess.mean() / downside * np.sqrt(periods_per_year)


def compute_calmar_ratio(cagr, max_drawdown):
    """Calmar = CAGR / |max drawdown|. NaN if there was no drawdown."""
    if not max_drawdown or np.isnan(max_drawdown):
        return np.nan
    return cagr / abs(max_drawdown)


def compute_round_trips(cash, trade, initial_capital):
    """
    Pair each executed BUY with the next executed SELL and return a list of
    round-trip P&L values (cash after the SELL minus cash just before the
    BUY). Because every entry is all-in, this is the full P&L of that trade,
    net of any transaction costs. A BUY with no closing SELL (a position
    still open on the last day) is not a completed round trip and is left out.
    """
    cash = np.asarray(cash, dtype=float)
    trade = np.asarray(trade, dtype=object)
    pnls = []
    cash_before_buy = None
    for i in range(len(trade)):
        if trade[i] == "BUY":
            cash_before_buy = cash[i - 1] if i > 0 else initial_capital
        elif trade[i] == "SELL" and cash_before_buy is not None:
            pnls.append(cash[i] - cash_before_buy)
            cash_before_buy = None
    return pnls


def compute_risk_metrics(portfolio_value, max_drawdown, shares=None, trade=None,
                         cash=None, initial_capital=None, n_trades=None,
                         risk_free_rate=0.0,
                         periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Risk-adjusted metrics for one equity curve, as a flat dict:

        cagr, annual_volatility, sharpe, sortino, calmar,
        n_trades, round_trips, win_rate, time_in_market

    shares : per-day share count, used for time_in_market (% of days with
        a position). If omitted, time_in_market is NaN.
    trade, cash : the backtest's Trade ("BUY"/"SELL"/"") and Cash columns,
        used for n_trades (count of executions, buys + sells) and the
        round-trip win rate. If omitted, pass n_trades directly (e.g. 1 for
        Buy & Hold) and win_rate is NaN.
    """
    daily_returns = compute_daily_returns(portfolio_value)
    cagr = compute_cagr(portfolio_value, periods_per_year)

    round_trips = []
    if trade is not None:
        trade_arr = np.asarray(trade, dtype=object)
        n_trades = int(np.isin(trade_arr, ["BUY", "SELL"]).sum())
        if cash is not None:
            round_trips = compute_round_trips(cash, trade_arr, initial_capital)

    win_rate = (sum(p > 0 for p in round_trips) / len(round_trips)
                if round_trips else np.nan)
    time_in_market = ((np.asarray(shares) > 0).mean()
                      if shares is not None else np.nan)

    return {
        "cagr": cagr,
        "annual_volatility": compute_annualized_volatility(daily_returns, periods_per_year),
        "sharpe": compute_sharpe_ratio(daily_returns, risk_free_rate, periods_per_year),
        "sortino": compute_sortino_ratio(daily_returns, risk_free_rate, periods_per_year),
        "calmar": compute_calmar_ratio(cagr, max_drawdown),
        "n_trades": n_trades if n_trades is not None else np.nan,
        "round_trips": len(round_trips),
        "win_rate": win_rate,
        "time_in_market": time_in_market,
    }
