"""
Shared computational pipeline: data -> indicators -> Monte Carlo Prob_Up ->
signals -> backtest -> metrics -> Buy & Hold benchmark.

This is pure computation -- no printing, no plotting, no Streamlit calls.
main.py, app.py, and every experiment/verification script (verify_closed_form.py,
seed sweep, ablation, bootstrap, etc.) all call run_pipeline() so that every
one of them runs the exact same stack, with the exact same defaults, instead
of three or four independently-drifting copies of the same logic. This
module was extracted after a piece of external review pointed out the
duplication between main.py and app.py -- extracting it here means the next
script (and the one after that) doesn't have to duplicate it a third time.
"""

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.data_loader import load_stock_data, adjust_ohlc
from src.indicators import (
    calculate_log_returns,
    calculate_moving_average,
    calculate_rolling_mean,
    calculate_rolling_volatility,
    calculate_vwap,
)
from src.random_walk import compute_historical_prob_up
from src.signals import generate_signals
from src.portfolio import run_backtest, run_buy_and_hold
from src.metrics import summarize_performance, compute_risk_metrics


@dataclass
class PipelineConfig:
    """All tunable parameters for one run of the pipeline, in one place.

    Defaults match what main.py/app.py have used throughout this project
    (seed=123, thresholds from the original spec, transaction costs off).
    Experiment scripts should construct their own PipelineConfig (or use
    dataclasses.replace(default_config, **overrides)) rather than editing
    these defaults, so the "official" published numbers stay reproducible.
    """
    price_column: str = "Adj Close"
    rolling_window: int = 20
    ma_short: int = 20
    ma_long: int = 50
    forecast_horizon: int = 5
    n_simulations: int = 1000
    prob_up_seed: Optional[int] = 123

    buy_probability_threshold: float = 0.70
    sell_probability_threshold: float = 0.30
    buy_score_threshold: int = 2
    sell_score_threshold: int = -2

    initial_capital: float = 100_000.0
    execution_price_column: str = "Adj Open"
    transaction_cost_pct: float = 0.0
    # Annual risk-free rate used by Sharpe/Sortino (0.0 = excess over zero).
    risk_free_rate: float = 0.0


@dataclass
class PipelineResult:
    df: pd.DataFrame
    perf: dict
    bh_perf: dict
    config: PipelineConfig = field(repr=False)


def build_features(data_source, config: PipelineConfig = None,
                    date_format: str = "%Y-%m-%d") -> pd.DataFrame:
    """
    Build just the feature frame: adjusted OHLC, indicators, and Prob_Up.
    No signals, no backtest, no metrics.

    This is the layer several Day 1 experiments only need (the closed-form
    check and the calibration plot both stop at Prob_Up -- neither one
    touches a portfolio). run_pipeline() below calls this function first,
    then layers signals/backtest/metrics on top, so the feature-building
    logic itself is never duplicated between "just show me Prob_Up" scripts
    and "run the whole strategy" scripts.

    Raises ValueError if ma_short >= ma_long: calculate_moving_average
    writes to a column literally named f"MA{window}", so equal values
    would silently collide into one column, and inverted values would
    silently invert every "short-term vs long-term trend" comparison in
    signals.py without erroring -- exactly the kind of silent failure this
    project has tried to avoid elsewhere. This matters more once Day 3's
    parameter grid starts generating MA combinations automatically.
    """
    if config is None:
        config = PipelineConfig()
    if config.ma_short >= config.ma_long:
        raise ValueError(
            f"ma_short ({config.ma_short}) must be < ma_long ({config.ma_long}): "
            f"calculate_moving_average writes to column 'MA{{window}}', so equal "
            f"values collide into one column, and inverted values silently invert "
            f"the short/long trend semantics signals.py relies on."
        )

    df = load_stock_data(data_source, date_format=date_format)
    df = adjust_ohlc(df)

    df = calculate_log_returns(df, price_col=config.price_column)
    df = calculate_moving_average(df, price_col=config.price_column, window=config.ma_short)
    df = calculate_moving_average(df, price_col=config.price_column, window=config.ma_long)
    df = calculate_rolling_mean(df, return_col="Return", window=config.rolling_window)
    df = calculate_rolling_volatility(df, return_col="Return", window=config.rolling_window)
    df = calculate_vwap(
        df, window=config.rolling_window,
        high_col="Adj High", low_col="Adj Low", close_col=config.price_column,
    )

    df["Prob_Up"] = compute_historical_prob_up(
        df, price_col=config.price_column, horizon=config.forecast_horizon,
        n_simulations=config.n_simulations, seed=config.prob_up_seed,
    )
    return df


def run_pipeline(data_source, config: PipelineConfig = None,
                  date_format: str = "%Y-%m-%d") -> PipelineResult:
    """
    Run the full pipeline on one stock's OHLCV data: build_features() above,
    plus signals, backtest, metrics, and the Buy & Hold benchmark.

    Parameters
    ----------
    data_source : str, path, or file-like object
        Anything pandas.read_csv accepts -- a path, or an uploaded-file
        buffer (e.g. Streamlit's UploadedFile).
    config : PipelineConfig
        Defaults to PipelineConfig() (the project's published settings) if
        not given.
    date_format : str
        Passed through to load_stock_data.

    Returns
    -------
    PipelineResult
        df     -- full dataframe: raw OHLCV, adjusted OHLC, indicators,
                  Prob_Up, Score/Signal/Reason, backtest columns
                  (Cash/Shares/Portfolio_Value/Trade/...), Daily_Return/
                  Cumulative_Return/Drawdown, and the Buy & Hold columns
                  (BH_Portfolio_Value/BH_Cumulative_Return/BH_Drawdown).
        perf   -- summarize_performance() dict for the strategy, plus the
                  compute_risk_metrics() keys (cagr, sharpe, sortino, ...).
        bh_perf-- the same for Buy & Hold.
    """
    if config is None:
        config = PipelineConfig()

    df = build_features(data_source, config, date_format=date_format)

    df = generate_signals(
        df, price_col=config.price_column,
        ma_short_col=f"MA{config.ma_short}", ma_long_col=f"MA{config.ma_long}",
        buy_prob_threshold=config.buy_probability_threshold,
        sell_prob_threshold=config.sell_probability_threshold,
        buy_score_threshold=config.buy_score_threshold,
        sell_score_threshold=config.sell_score_threshold,
    )

    backtest = run_backtest(
        df, signal_col="Signal", mark_price_col=config.price_column,
        execution_price_col=config.execution_price_column,
        initial_capital=config.initial_capital,
        transaction_cost_pct=config.transaction_cost_pct,
    )
    df = pd.concat([df, backtest], axis=1)

    perf = summarize_performance(
        df["Portfolio_Value"], config.initial_capital, dates=df["Date"], label="Strategy"
    )
    df["Daily_Return"] = perf["daily_returns"]
    df["Cumulative_Return"] = perf["cumulative_return"]
    df["Running_Peak"] = perf["running_peak"]
    df["Drawdown"] = perf["drawdown"]
    perf.update(compute_risk_metrics(
        df["Portfolio_Value"], perf["max_drawdown"],
        shares=df["Shares"], trade=df["Trade"], cash=df["Cash"],
        initial_capital=config.initial_capital,
        risk_free_rate=config.risk_free_rate,
    ))

    bh = run_buy_and_hold(
        df, mark_price_col=config.price_column,
        execution_price_col=config.execution_price_column,
        initial_capital=config.initial_capital,
    )
    df["BH_Portfolio_Value"] = bh["Portfolio_Value"]
    bh_perf = summarize_performance(
        df["BH_Portfolio_Value"], config.initial_capital, dates=df["Date"], label="Buy & Hold"
    )
    df["BH_Cumulative_Return"] = bh_perf["cumulative_return"]
    df["BH_Drawdown"] = bh_perf["drawdown"]
    bh_perf.update(compute_risk_metrics(
        df["BH_Portfolio_Value"], bh_perf["max_drawdown"],
        shares=bh["Shares"], n_trades=1 if bh["Shares"].iloc[0] > 0 else 0,
        risk_free_rate=config.risk_free_rate,
    ))

    return PipelineResult(df=df, perf=perf, bh_perf=bh_perf, config=config)
