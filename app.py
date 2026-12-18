"""
Interactive UI for the Enhanced Random Walk Trading Strategy.

Lets someone reviewing this project (e.g. an interviewer) upload their own
OHLCV CSV, adjust the strategy's config in the sidebar, and watch the same
pipeline from main.py run end to end with live charts -- without touching
any code. Both main.py and this file call pipeline.run_pipeline(), so the
actual computation is never duplicated between them.

Run with:
    streamlit run app.py
"""

import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from pipeline import PipelineConfig, run_pipeline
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
# Sidebar: data source + configuration (mirrors pipeline.PipelineConfig)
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
prob_up_seed = st.sidebar.number_input(
    "Random seed", 0, 999999, 123,
    help="Different seeds can produce meaningfully different backtest results "
         "-- see the Monte Carlo tab after running.",
)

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
risk_free_rate = st.sidebar.number_input(
    "Risk-free rate (%, annual, for Sharpe/Sortino)", 0.0, 20.0, 0.0, step=0.25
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


def validate_columns(raw_df):
    missing = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if not no_adj_close and "Adj Close" not in raw_df.columns:
        missing.append("Adj Close")
    return missing


if not run_clicked:
    st.info("Configure the run in the sidebar, then click **Run pipeline**.")
    st.stop()

# ---------------------------------------------------------------------------
# Validate input before handing it to the pipeline -- friendly error
# messages here are a UI concern, not something pipeline.py needs to know
# about, so this validation stays in app.py.
# ---------------------------------------------------------------------------
data_source = uploaded_file if uploaded_file is not None else "data/sample_ohlcv.csv"

with st.status("Running the pipeline...", expanded=True) as status:
    st.write("Validating input")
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

    if len(raw_check) < ma_long + 1:
        status.update(label="Not enough data", state="error")
        st.error(
            f"This dataset has too few rows ({len(raw_check)}) to warm up the "
            f"indicators (needs at least {ma_long + 1} rows for a {ma_long}-day "
            f"moving average). Upload a longer history or lower the MA/window sizes."
        )
        st.stop()

    if no_adj_close:
        # load_stock_data reads the file itself; inject a stand-in Adj Close
        # by pre-processing raw_check and handing THAT to the pipeline instead
        # of the original file/buffer, since adjust_ohlc requires Adj Close.
        raw_check["Date"] = pd.to_datetime(raw_check["Date"], format=date_format)
        raw_check["Adj Close"] = raw_check["Close"]
        data_source = raw_check.to_csv(index=False)
        import io
        data_source = io.StringIO(data_source)
        run_date_format = "%Y-%m-%d"
    else:
        run_date_format = date_format

    st.write(f"Running pipeline ({n_simulations} sims x {forecast_horizon}d Monte Carlo, "
             f"seed {prob_up_seed})")

    config = PipelineConfig(
        rolling_window=rolling_window,
        ma_short=ma_short,
        ma_long=ma_long,
        forecast_horizon=forecast_horizon,
        n_simulations=n_simulations,
        prob_up_seed=prob_up_seed,
        buy_probability_threshold=buy_prob_threshold,
        sell_probability_threshold=sell_prob_threshold,
        buy_score_threshold=buy_score_threshold,
        sell_score_threshold=sell_score_threshold,
        initial_capital=initial_capital,
        transaction_cost_pct=transaction_cost_pct,
        risk_free_rate=risk_free_rate,
    )

    try:
        result = run_pipeline(data_source, config, date_format=run_date_format)
    except Exception as e:
        status.update(label="Pipeline failed", state="error")
        st.error(f"The pipeline raised an error: {e}")
        st.stop()

    df = result.df
    perf = result.perf
    bh_perf = result.bh_perf
    price_column = config.price_column

    st.write("Rendering charts")
    plot_strategy_overview(df, price_col=price_column, ma_short_col=f"MA{ma_short}",
                            ma_long_col=f"MA{ma_long}", vwap_col="VWAP")
    plot_portfolio_value(df, initial_capital=initial_capital)
    plot_drawdown(df)
    plot_portfolio_value(df, benchmark_col="BH_Portfolio_Value", initial_capital=initial_capital,
                          save_path="plots/portfolio_vs_benchmark.png")
    plot_drawdown(df, benchmark_drawdown_col="BH_Drawdown", save_path="plots/drawdown_vs_benchmark.png")

    status.update(label="Pipeline complete", state="complete")

st.success(f"Done -- {len(df)} rows, Monte Carlo scored {df['Prob_Up'].notna().sum()} days.")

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
        f"{rolling_window}-day window -- no future data is used. Note: with "
        f"only {n_simulations} simulated paths, Prob_Up carries real sampling "
        "noise -- see the project's verification scripts for how much."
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

    def _fmt(value, kind):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "n/a"
        return {
            "money": f"{value:,.2f}",
            "pct": f"{value:.2%}",
            "int": f"{value:.0f}",
        }.get(kind, f"{value:.2f}")

    comparison_rows = [
        ("Final value", "final_value", "money"),
        ("Net profit", "net_profit", "money"),
        ("Total return", "total_return", "pct"),
        ("CAGR", "cagr", "pct"),
        ("Annualised volatility", "annual_volatility", "pct"),
        ("Sharpe", "sharpe", "ratio"),
        ("Sortino", "sortino", "ratio"),
        ("Max drawdown", "max_drawdown", "pct"),
        ("Calmar", "calmar", "ratio"),
        ("Trades (executions)", "n_trades", "int"),
        ("Round-trip win rate", "win_rate", "pct"),
        ("Time in market", "time_in_market", "pct"),
    ]
    comparison = pd.DataFrame(
        {
            "Strategy": [_fmt(perf[k], kind) for _, k, kind in comparison_rows],
            "Buy & Hold": [_fmt(bh_perf[k], kind) for _, k, kind in comparison_rows],
        },
        index=[name for name, _, _ in comparison_rows],
    )
    st.table(comparison)
    st.caption(
        f"Risk-free rate {config.risk_free_rate:.2%} p.a.; transaction cost "
        f"{config.transaction_cost_pct:.2%} per side (strategy only). Win rate is "
        f"over {perf['round_trips']} completed round trips."
    )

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
