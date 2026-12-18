import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    compute_cagr,
    compute_drawdown,
    compute_risk_metrics,
    compute_round_trips,
    compute_sharpe_ratio,
)


def test_drawdown_is_never_positive():
    rng = np.random.default_rng(1)
    value = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))))
    _, drawdown = compute_drawdown(value)
    assert (drawdown <= 0).all()
    assert drawdown.iloc[0] == 0


def test_pipeline_drawdowns_are_never_positive(pipeline_result):
    df = pipeline_result.df
    assert (df["Drawdown"] <= 0).all()
    assert (df["BH_Drawdown"] <= 0).all()


def test_cagr_of_doubling_over_two_years():
    value = pd.Series(np.linspace(100, 200, 2 * 252 + 1))
    assert compute_cagr(value) == pytest.approx(2 ** 0.5 - 1)


def test_sharpe_uses_annual_risk_free_rate():
    returns = pd.Series([0.001, 0.002, -0.001, 0.0015] * 50)
    rf = 0.05
    excess = returns - rf / 252
    expected = excess.mean() / excess.std() * np.sqrt(252)
    assert compute_sharpe_ratio(returns, risk_free_rate=rf) == pytest.approx(expected)


def test_round_trip_pnl_and_win_rate():
    # Buy with 1000 cash, sell for 1100 (win); buy again, sell for 1050 (loss);
    # then a final buy that is still open and must not count.
    trade = ["", "BUY", "", "SELL", "BUY", "SELL", "BUY"]
    cash = [1000, 0, 0, 1100, 0, 1050, 0]
    assert compute_round_trips(cash, trade, 1000) == [100, -50]

    value = pd.Series([1000, 1000, 1080, 1100, 1100, 1050, 1050], dtype=float)
    m = compute_risk_metrics(value, max_drawdown=-0.05, shares=[0, 1, 1, 0, 1, 0, 1],
                             trade=trade, cash=cash, initial_capital=1000)
    assert m["n_trades"] == 5  # 3 buys + 2 sells
    assert m["round_trips"] == 2
    assert m["win_rate"] == 0.5
    assert m["time_in_market"] == pytest.approx(4 / 7)
