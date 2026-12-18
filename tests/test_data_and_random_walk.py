import numpy as np
import pandas as pd

from src.data_loader import adjust_ohlc
from src.indicators import (
    calculate_log_returns,
    calculate_rolling_mean,
    calculate_rolling_volatility,
)
from src.random_walk import compute_historical_prob_up, simulate_monte_carlo_paths
from tests.conftest import make_ohlcv


def test_adjust_ohlc_scales_by_adj_close_over_close():
    df = pd.DataFrame({
        "Open": [10.0, 20.0], "High": [12.0, 22.0], "Low": [9.0, 19.0],
        "Close": [11.0, 21.0], "Adj Close": [5.5, 21.0],
    })
    out = adjust_ohlc(df.copy())
    factor = df["Adj Close"] / df["Close"]  # 0.5, then 1.0
    np.testing.assert_allclose(out["Adj Open"], df["Open"] * factor)
    np.testing.assert_allclose(out["Adj High"], df["High"] * factor)
    np.testing.assert_allclose(out["Adj Low"], df["Low"] * factor)
    np.testing.assert_allclose(out["Adj Open"], [5.0, 20.0])


def test_monte_carlo_paths_reproducible_with_seed():
    kwargs = dict(start_price=100, mu=0.0005, sigma=0.02, horizon=5, n_simulations=200)
    a = simulate_monte_carlo_paths(**kwargs, rng=42)
    b = simulate_monte_carlo_paths(**kwargs, rng=42)
    c = simulate_monte_carlo_paths(**kwargs, rng=43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def _features(n=120):
    df = make_ohlcv(n=n)
    df = calculate_log_returns(df, price_col="Adj Close")
    df = calculate_rolling_mean(df, return_col="Return", window=20)
    return calculate_rolling_volatility(df, return_col="Return", window=20)


def test_historical_prob_up_reproducible_and_bounded():
    df = _features()
    a = compute_historical_prob_up(df, n_simulations=200, seed=123)
    b = compute_historical_prob_up(df, n_simulations=200, seed=123)
    pd.testing.assert_series_equal(a, b)

    scored = a.dropna()
    assert len(scored) > 0
    assert ((scored >= 0) & (scored <= 1)).all()
    # Warm-up rows get NaN rather than a made-up probability.
    assert a.iloc[:20].isna().all()
