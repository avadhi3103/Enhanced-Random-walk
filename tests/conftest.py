import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n=300, seed=0, start_price=100.0):
    """Synthetic daily OHLCV with Adj Close below Close (as after dividends)."""
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    # Adjustment factor rises from 0.8 to 1.0, as a back-adjusted series does.
    factor = np.linspace(0.8, 1.0, n)
    return pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Adj Close": close * factor,
        "Volume": rng.integers(1_000_000, 5_000_000, n),
    })


@pytest.fixture
def ohlcv_csv(tmp_path):
    path = tmp_path / "synthetic.csv"
    make_ohlcv().to_csv(path, index=False)
    return path


@pytest.fixture
def pipeline_result(ohlcv_csv):
    from pipeline import PipelineConfig, run_pipeline
    # Fewer simulations than the published default, only to keep tests fast.
    return run_pipeline(ohlcv_csv, PipelineConfig(n_simulations=200))
