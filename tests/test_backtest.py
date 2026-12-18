import numpy as np
import pandas as pd

from src.portfolio import run_backtest, run_buy_and_hold


def _frame(signals):
    n = len(signals)
    return pd.DataFrame({
        "Signal": signals,
        # Open and Close differ every day, so using the wrong one is detectable.
        "Adj Open": 100.0 + np.arange(n) * 10,
        "Adj Close": 105.0 + np.arange(n) * 10,
    })


def test_buy_signal_executes_at_next_days_open():
    df = _frame(["HOLD", "HOLD", "BUY", "HOLD", "HOLD"])
    bt = run_backtest(df, initial_capital=1_000.0)

    assert bt["Trade"].iloc[2] == ""          # never on the signal day
    assert bt["Shares"].iloc[2] == 0
    assert bt["Trade"].iloc[3] == "BUY"       # day t+1
    assert bt["Trade_Price"].iloc[3] == df["Adj Open"].iloc[3]
    assert bt["Shares"].iloc[3] == int(1_000.0 // df["Adj Open"].iloc[3])


def test_sell_signal_executes_at_next_days_open():
    df = _frame(["BUY", "HOLD", "SELL", "HOLD"])
    bt = run_backtest(df, initial_capital=1_000.0)

    assert bt["Trade"].iloc[2] == ""
    assert bt["Trade"].iloc[3] == "SELL"
    assert bt["Trade_Price"].iloc[3] == df["Adj Open"].iloc[3]
    assert bt["Shares"].iloc[3] == 0


def test_signal_on_last_day_never_executes():
    df = _frame(["HOLD", "HOLD", "BUY"])
    bt = run_backtest(df, initial_capital=1_000.0)
    assert (bt["Trade"] == "").all()


def test_every_pipeline_trade_follows_previous_days_signal(pipeline_result):
    df = pipeline_result.df
    trade_rows = df.index[df["Trade"] != ""]
    assert len(trade_rows) > 0
    for i in trade_rows:
        assert i > 0
        assert df.loc[i - 1, "Signal"] == df.loc[i, "Trade"]
        assert df.loc[i, "Trade_Price"] == df.loc[i, "Adj Open"]


def test_buy_and_hold_value_is_shares_times_price_plus_cash():
    df = _frame(["HOLD"] * 6)
    bh = run_buy_and_hold(df, initial_capital=1_000.0)

    entry = df["Adj Open"].iloc[0]
    shares = int(1_000.0 // entry)
    cash = 1_000.0 - shares * entry
    assert (bh["Shares"] == shares).all()
    np.testing.assert_allclose(bh["Cash"], cash)
    np.testing.assert_allclose(bh["Portfolio_Value"], shares * df["Adj Close"] + cash)
