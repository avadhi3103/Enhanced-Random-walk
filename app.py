"""
Interactive UI for the Enhanced Random Walk Trading Strategy.

Lets someone reviewing this project (e.g. an interviewer) upload their own
OHLCV CSV, adjust the strategy's config in the sidebar, and watch the same
10-phase pipeline from main.py run end to end with live charts -- without
touching any code. Every calculation here calls the exact same functions
in src/ that main.py uses; this file is purely an interactive orchestration
layer, not a second implementation of the strategy.

Run with:
    streamlit run app.py
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from src.data_loader import load_stock_data, adjust_ohlc
from src.indicators import (
    calculate_log_returns,
    calculate_moving_average,
    calculate_rolling_mean,
    calculate_rolling_volatility,
    calculate_vwap,
)
from src.random_walk import (
    simulate_monte_carlo_paths,
    summarize_simulation,
    compute_historical_prob_up,
)
from src.signals import generate_signals
from src.portfolio import run_backtest, run_buy_and_hold
from src.metrics import summarize_performance
from src.visualization import plot_strategy_overview, plot_portfolio_value, plot_drawdown

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
DATE_FORMAT_PRESETS = {
    "YYYY-MM-DD (2023-01-31)": "%Y-%m-%d",
    "DD-MM-YYYY (31-01-2023)": "%d-%m-%Y",
    "MM/DD/YYYY (01/31/2023)": "%m/%d/%Y",
}

st.set_page_config(page_title="Enhanced Random Walk Strategy", layout="wide")

os.makedirs("plots", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
plt.style.use("ggplot")


# ---------------------------------------------------------------------------
# Sidebar: data source + configuration (mirrors main.py's config block)
# ---------------------------------------------------------------------------
st.sidebar.title("Configuration")

st.sidebar.subheader("Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload a stock CSV (Date, Open, High, Low, Close, Adj Close, Volume)",
    type=["csv"],
)
use_sample = uploaded_file is None
if use_sample:
    st.sidebar.caption("No file uploaded -- using the bundled sample dataset.")

date_format_label = st.sidebar.selectbox("Date format in the CSV", list(DATE_FORMAT_PRESETS.keys()))
date_format = DATE_FORMAT_PRESETS[date_format_label]

no_adj_close = st.sidebar.checkbox(
    "My CSV has no Adj Close column -- use Close instead",
    help="Skips dividend/split adjustment. Only use this if you're certain "
         "the stock had no splits or dividends in this date range, or you "
         "accept unadjusted prices for this test.",
)

st.sidebar.subheader("Indicators")
rolling_window = st.sidebar.number_input("Rolling window (mu, sigma, VWAP)", 5, 100, 20)
ma_short = st.sidebar.number_input("Short moving average", 5, 100, 20)
ma_long = st.sidebar.number_input("Long moving average", 10, 300, 50)

st.sidebar.subheader("Monte Carlo")
forecast_horizon = st.sidebar.number_input("Forecast horizon (days)", 1, 60, 5)
n_simulations = st.sidebar.number_input("Simulations per day", 100, 20000, 1000, step=100)

st.sidebar.subheader("Signal thresholds")
buy_prob_threshold = st.sidebar.slider("Buy probability threshold", 0.5, 0.99, 0.70)
sell_prob_threshold = st.sidebar.slider("Sell probability threshold", 0.01, 0.5, 0.30)
buy_score_threshold = st.sidebar.slider("Buy score threshold", 0, 4, 2)
sell_score_threshold = st.sidebar.slider("Sell score threshold", -4, 0, -2)

st.sidebar.subheader("Backtest")
initial_capital = st.sidebar.number_input("Initial capital", 1_000.0, 100_000_000.0, 100_000.0, step=10_000.0)
transaction_cost_pct = st.sidebar.number_input(
    "Transaction cost (%, per trade)", 0.0, 5.0, 0.0, step=0.05
) / 100

run_clicked = st.sidebar.button("Run pipeline", type="primary")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Enhanced Random Walk Trading Strategy")
st.markdown(
    "Rolling-window Monte Carlo random walk simulation, filtered by moving-"
    "average trend and VWAP price/volume context, into a scored BUY/SELL/"
    "HOLD signal -- backtested with full portfolio tracking and benchmarked "
    "against Buy & Hold. Upload any stock's OHLCV CSV in the sidebar and "
    "click **Run pipeline**."
)


def validate_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if not no_adj_close and "Adj Close" not in df.columns:
        missing.append("Adj Close")
    return missing


if not run_clicked:
    st.info("Configure the run in the sidebar, then click **Run pipeline**.")
    st.stop()

# ---------------------------------------------------------------------------
# Phase 1: Load data
# ---------------------------------------------------------------------------
data_source = uploaded_file if uploaded_file is not None else "data/stocks_test.csv.csv"

with st.status("Running the pipeline...", expanded=True) as status:
    st.write("Phase 1/10 -- loading data")
    try:
        raw_check = pd.read_csv(data_source)
        if uploaded_file is not None:
            uploaded_file.seek(0)
    except Exception as e:
        status.update(label="Failed to read CSV", state="error")
        st.error(f"Could not read this file as CSV: {e}")
        st.stop()

    missing_cols = validate_columns(raw_check)
    if missing_cols:
        status.update(label="Column validation failed", state="error")
        st.error(
            f"This CSV is missing required column(s): {', '.join(missing_cols)}. "
            f"Expected schema: Date, Open, High, Low, Close, Adj Close, Volume "
            f"(or check 'use Close instead' in the sidebar if there's no Adj Close)."
        )
        st.stop()

    try:
        df = load_stock_data(data_source, date_format=date_format)
    except Exception as e:
        status.update(label="Date parsing failed", state="error")
        st.error(
            f"Could not parse the Date column with format '{date_format}': {e}. "
            f"Try a different date format in the sidebar."
        )
        st.stop()

    if no_adj_close:
        df["Adj Close"] = df["Close"]

    df = adjust_ohlc(df)
    price_column = "Adj Close"

    # -----------------------------------------------------------------
    # Phase 2-3: Indicators
    # -----------------------------------------------------------------
    st.write("Phase 2-3/10 -- computing indicators (returns, MA, VWAP)")
    df = calculate_log_returns(df, price_col=price_column)
    df = calculate_moving_average(df, price_col=price_column, window=ma_short)
    df = calculate_moving_average(df, price_col=price_column, window=ma_long)
    df = calculate_rolling_mean(df, return_col="Return", window=rolling_window)
    df = calculate_rolling_volatility(df, return_col="Return", window=rolling_window)
    df = calculate_vwap(
        df, window=rolling_window,
        high_col="Adj High", low_col="Adj Low", close_col=price_column,
    )

    if df.dropna(subset=["Return", f"MA{ma_short}", f"MA{ma_long}",
                         "Rolling_Mean", "Rolling_Volatility", "VWAP"]).empty:
        status.update(label="Not enough data", state="error")
        st.error(
            f"This dataset has too few rows to warm up the indicators "
            f"(needs at least {ma_long + 1} rows for a {ma_long}-day moving "
            f"average). Upload a longer history or lower the MA/window sizes."
        )
        st.stop()

    # -----------------------------------------------------------------
    # Phase 4-5: Monte Carlo engine + historical Prob_Up
    # -----------------------------------------------------------------
    st.write(f"Phase 4-5/10 -- Monte Carlo ({n_simulations} sims x {forecast_horizon}d) for every day")
    t0 = time.time()
    df["Prob_Up"] = compute_historical_prob_up(
        df, price_col=price_column, horizon=forecast_horizon,
        n_simulations=n_simulations, seed=123,
    )
    mc_elapsed = time.time() - t0

    # -----------------------------------------------------------------
    # Phase 6: Signals
    # -----------------------------------------------------------------
    st.write("Phase 6/10 -- generating BUY/SELL/HOLD signals")
    df = generate_signals(
        df, price_col=price_column,
        ma_short_col=f"MA{ma_short}", ma_long_col=f"MA{ma_long}",
        buy_prob_threshold=buy_prob_threshold, sell_prob_threshold=sell_prob_threshold,
        buy_score_threshold=buy_score_threshold, sell_score_threshold=sell_score_threshold,
    )

    # -----------------------------------------------------------------
    # Phase 7: Backtest
    # -----------------------------------------------------------------
    st.write("Phase 7/10 -- running the portfolio backtest")
    backtest = run_backtest(
        df, signal_col="Signal", mark_price_col=price_column,
        execution_price_col="Adj Open", initial_capital=initial_capital,
        transaction_cost_pct=transaction_cost_pct,
    )
    df = pd.concat([df, backtest], axis=1)

    # -----------------------------------------------------------------
    # Phase 8: Metrics
    # -----------------------------------------------------------------
    st.write("Phase 8/10 -- computing performance metrics")
    perf = summarize_performance(df["Portfolio_Value"], initial_capital, dates=df["Date"], label="Strategy")
    df["Daily_Return"] = perf["daily_returns"]
    df["Cumulative_Return"] = perf["cumulative_return"]
    df["Running_Peak"] = perf["running_peak"]
    df["Drawdown"] = perf["drawdown"]

    # -----------------------------------------------------------------
    # Phase 9: Visualization
    # -----------------------------------------------------------------
    st.write("Phase 9/10 -- rendering charts")
    plot_strategy_overview(df, price_col=price_column, ma_short_col=f"MA{ma_short}",
                            ma_long_col=f"MA{ma_long}", vwap_col="VWAP")
    plot_portfolio_value(df, initial_capital=initial_capital)
    plot_drawdown(df)

    # -----------------------------------------------------------------
    # Phase 10: Buy & Hold benchmark
    # -----------------------------------------------------------------
    st.write("Phase 10/10 -- Buy & Hold benchmark")
    bh = run_buy_and_hold(df, mark_price_col=price_column,
                           execution_price_col="Adj Open", initial_capital=initial_capital)
    df["BH_Portfolio_Value"] = bh["Portfolio_Value"]
    bh_perf = summarize_performance(df["BH_Portfolio_Value"], initial_capital, dates=df["Date"], label="Buy & Hold")
    df["BH_Cumulative_Return"] = bh_perf["cumulative_return"]
    df["BH_Drawdown"] = bh_perf["drawdown"]

    plot_portfolio_value(df, benchmark_col="BH_Portfolio_Value", initial_capital=initial_capital,
                          save_path="plots/portfolio_vs_benchmark.png")
    plot_drawdown(df, benchmark_drawdown_col="BH_Drawdown", save_path="plots/drawdown_vs_benchmark.png")

    status.update(label="Pipeline complete", state="complete")

st.success(f"Done -- {len(df)} rows, Monte Carlo scored {df['Prob_Up'].notna().sum()} days in {mc_elapsed:.1f}s.")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
tab_overview, tab_mc, tab_signals, tab_backtest, tab_benchmark, tab_data = st.tabs(
    ["Strategy overview", "Monte Carlo", "Signals", "Backtest", "Benchmark", "Raw data"]
)

with tab_overview:
    st.subheader("Price, moving averages, VWAP, and executed trades")
    st.image("plots/strategy_overview.png", use_container_width=True)

with tab_mc:
    st.subheader("Monte Carlo probability over time")
    st.caption(
        "For every day, mu_t/sigma_t come only from that day's trailing "
        f"{rolling_window}-day window -- no future data is used."
    )
    last = df.dropna(subset=["Prob_Up"]).iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest Prob_Up", f"{last['Prob_Up']:.1%}")
    c2.metric("Latest mu_t (daily)", f"{last['Rolling_Mean']:.4%}")
    c3.metric("Latest sigma_t (daily)", f"{last['Rolling_Volatility']:.4%}")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(df["Date"], df[price_column], linewidth=1.0)
    ax1.set_ylabel("Price")
    ax2.plot(df["Date"], df["Prob_Up"], color="darkorange", linewidth=0.8)
    ax2.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax2.set_ylabel("Prob_Up")
    st.pyplot(fig)

with tab_signals:
    st.subheader("Signal distribution")
    scored = df.dropna(subset=["Score"])
    st.bar_chart(scored["Signal"].value_counts())
    st.subheader("Example reasons")
    for label in ["BUY", "SELL", "HOLD"]:
        rows = scored[scored["Signal"] == label]
        if len(rows) > 0:
            r = rows.iloc[0]
            st.markdown(f"**{label}** ({r['Date'].date()}): {r['Reason']}")

with tab_backtest:
    st.subheader("Executed trades")
    trades = df[df["Trade"] != ""]
    st.dataframe(trades[["Date", "Trade", "Trade_Price", "Shares", "Cash"]], use_container_width=True)
    st.subheader("Portfolio value and drawdown")
    st.image("plots/portfolio_value.png", use_container_width=True)
    st.image("plots/drawdown.png", use_container_width=True)

with tab_benchmark:
    st.subheader("Strategy vs Buy & Hold")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Strategy**")
        st.metric("Final value", f"{perf['final_value']:,.2f}")
        st.metric("Net profit", f"{perf['net_profit']:,.2f}")
        st.metric("Total return", f"{perf['total_return']:.2%}")
        st.metric("Max drawdown", f"{perf['max_drawdown']:.2%}")
    with c2:
        st.markdown("**Buy & Hold**")
        st.metric("Final value", f"{bh_perf['final_value']:,.2f}")
        st.metric("Net profit", f"{bh_perf['net_profit']:,.2f}")
        st.metric("Total return", f"{bh_perf['total_return']:.2%}")
        st.metric("Max drawdown", f"{bh_perf['max_drawdown']:.2%}")

    gap = perf["total_return"] - bh_perf["total_return"]
    verdict = "outperformed" if gap > 0 else "underperformed"
    st.markdown(f"Strategy **{verdict}** Buy & Hold by **{abs(gap):.2%}** total return over this period.")

    st.image("plots/portfolio_vs_benchmark.png", use_container_width=True)
    st.image("plots/drawdown_vs_benchmark.png", use_container_width=True)

with tab_data:
    st.subheader("Full resulting dataset")
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download full results as CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="strategy_results.csv",
        mime="text/csv",
    )
