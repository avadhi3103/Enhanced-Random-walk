import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# ---------------------------------------------------------------------------
# Configuration -- change these to point at a different stock / parameters.
# Nothing below this block should ever reference a specific ticker.
# ---------------------------------------------------------------------------
DATA_PATH = "data/stocks_test.csv.csv"
PRICE_COLUMN = "Adj Close"     # used for returns + moving averages
ROLLING_WINDOW = 20            # window for rolling mu, sigma, VWAP
MA_SHORT = 20
MA_LONG = 50
FORECAST_HORIZON = 5           # trading days ahead the Monte Carlo simulates
N_SIMULATIONS = 1000
MC_DEMO_SEED = 42              # reproducibility for THIS one-off demo only
PROB_UP_SEED = 123             # reproducibility for the full historical MC loop

# Phase 6 signal thresholds -- see src/signals.py for the scoring logic.
BUY_PROBABILITY_THRESHOLD = 0.70   # Prob_Up above this -> bullish MC condition
SELL_PROBABILITY_THRESHOLD = 0.30  # Prob_Up below this -> bearish MC condition
BUY_SCORE_THRESHOLD = 2            # total score >= this -> BUY
SELL_SCORE_THRESHOLD = -2          # total score <= this -> SELL

# Phase 7 backtest config
INITIAL_CAPITAL = 100_000.0
EXECUTION_PRICE_COLUMN = "Adj Open"  # next-day execution price
TRANSACTION_COST_PCT = 0.0           # 0 = off; e.g. 0.001 = 0.1% per trade

os.makedirs("plots", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

plt.style.use("ggplot")

# ---------------------------------------------------------------------------
# Phase 1: Load data
# ---------------------------------------------------------------------------
df = load_stock_data(DATA_PATH)
df = adjust_ohlc(df)  # Adj High / Adj Low, on the same basis as Adj Close

# ---------------------------------------------------------------------------
# Phase 2: Indicators
# ---------------------------------------------------------------------------
df = calculate_log_returns(df, price_col=PRICE_COLUMN)
df = calculate_moving_average(df, price_col=PRICE_COLUMN, window=MA_SHORT)
df = calculate_moving_average(df, price_col=PRICE_COLUMN, window=MA_LONG)
df = calculate_rolling_mean(df, return_col="Return", window=ROLLING_WINDOW)
df = calculate_rolling_volatility(df, return_col="Return", window=ROLLING_WINDOW)
df = calculate_vwap(
    df,
    window=ROLLING_WINDOW,
    high_col="Adj High",
    low_col="Adj Low",
    close_col=PRICE_COLUMN,
)

# ---------------------------------------------------------------------------
# Phase 3: Verify
# ---------------------------------------------------------------------------
print("Columns:", df.columns.tolist())
print()

print("First 5 rows (raw, before any indicator has warmed up):")
print(df.head())
print()

print(f"First fully warmed-up row (all of Return, MA{MA_LONG}, "
      f"Rolling_Mean/Volatility, VWAP populated):")
warm = df.dropna()
print(warm.head())
print()

print(f"Rows total: {len(df)} | Rows after warm-up (dropna): {len(warm)} "
      f"| Warm-up rows dropped: {len(df) - len(warm)}")
print()

print("Return / Rolling_Mean / Rolling_Volatility summarystats:")
print(df[["Return", "Rolling_Mean", "Rolling_Volatility"]].describe())
print()

print(f"Full-sample mean daily return : {df['Return'].mean():.6f}")
print(f"Full-sample daily volatility   : {df['Return'].std():.6f}")

# ---------------------------------------------------------------------------
# Verification plot: price vs MA20 vs MA50 vs VWAP
# ---------------------------------------------------------------------------
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df[PRICE_COLUMN], label=PRICE_COLUMN, linewidth=1.2)
plt.plot(df["Date"], df[f"MA{MA_SHORT}"], label=f"MA{MA_SHORT}")
plt.plot(df["Date"], df[f"MA{MA_LONG}"], label=f"MA{MA_LONG}")
plt.plot(df["Date"], df["VWAP"], label=f"VWAP ({ROLLING_WINDOW}d approx)", linestyle="--")
plt.title("Price, Moving Averages, VWAP Approximation")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.savefig("plots/indicators_check.png")
plt.close()

print()
print("Saved verification plot -> plots/indicators_check.png")

# ---------------------------------------------------------------------------
# Phase 4: Monte Carlo Random Walk engine -- one-off demo run.
#
# This uses mu_t/sigma_t from the LAST available row only, purely to prove
# the engine works and looks sane. The full historical loop -- estimating
# mu_t/sigma_t and a probability at EVERY past day using only data available
# up to that day -- is Phase 5, not this step.
# ---------------------------------------------------------------------------
current_date = df["Date"].iloc[-1]
current_price = df[PRICE_COLUMN].iloc[-1]
current_mu = df["Rolling_Mean"].iloc[-1]
current_sigma = df["Rolling_Volatility"].iloc[-1]

print()
print(f"Monte Carlo demo as of {current_date.date()}:")
print(f"  start_price = {current_price:.2f}  "
      f"mu_t = {current_mu:.6f}  sigma_t = {current_sigma:.6f}")

paths = simulate_monte_carlo_paths(
    start_price=current_price,
    mu=current_mu,
    sigma=current_sigma,
    horizon=FORECAST_HORIZON,
    n_simulations=N_SIMULATIONS,
    rng=MC_DEMO_SEED,
)
summary = summarize_simulation(paths, start_price=current_price)

print(f"  Mean final price ({FORECAST_HORIZON}d)  : {summary['mean_final_price']:.2f}")
print(f"  Median final price         : {summary['median_final_price']:.2f}")
print(f"  5th-95th pct final price   : "
      f"[{summary['q05_final_price']:.2f}, {summary['q95_final_price']:.2f}]")
print(f"  P(price up)                : {summary['prob_up']:.2%}")
print(f"  P(price down)              : {summary['prob_down']:.2%}")

# Fan chart: sample of simulated paths + quantile bands over the horizon.
days_axis = np.arange(FORECAST_HORIZON + 1)
q05 = np.quantile(paths, 0.05, axis=0)
q25 = np.quantile(paths, 0.25, axis=0)
q75 = np.quantile(paths, 0.75, axis=0)
q95 = np.quantile(paths, 0.95, axis=0)
mean_path = paths.mean(axis=0)

plt.figure(figsize=(10, 6))
sample = paths[:200].T  # plot a subset so individual lines stay visible
plt.plot(days_axis, sample, color="gray", alpha=0.06, linewidth=0.8)
plt.fill_between(days_axis, q05, q95, color="steelblue", alpha=0.15, label="5th-95th pct")
plt.fill_between(days_axis, q25, q75, color="steelblue", alpha=0.30, label="25th-75th pct")
plt.plot(days_axis, mean_path, color="navy", linewidth=2, label="Mean path")
plt.axhline(current_price, color="black", linestyle="--", linewidth=1, label="Start price")
plt.title(f"Monte Carlo Simulation ({N_SIMULATIONS} paths, {FORECAST_HORIZON}-day horizon)\n"
          f"as of {current_date.date()}")
plt.xlabel("Trading Days Ahead")
plt.ylabel("Price")
plt.legend()
plt.savefig("plots/monte_carlo_demo.png")
plt.close()

print("Saved Monte Carlo demo plot -> plots/monte_carlo_demo.png")

# ---------------------------------------------------------------------------
# Phase 5: Probability of upward movement for EVERY historical day.
#
# For each row t, mu_t/sigma_t/price_t are all values that were actually
# known at t (trailing rolling windows, today's own price) -- so Prob_Up_t
# is a legitimate "as of that day" estimate, not something computed with
# hindsight. Still not a trading decision -- that's Phase 6.
# ---------------------------------------------------------------------------
print()
print(f"Computing Prob_Up for all {len(df)} rows "
      f"({N_SIMULATIONS} sims x {FORECAST_HORIZON}d horizon each)...")

t0 = time.time()
df["Prob_Up"] = compute_historical_prob_up(
    df,
    price_col=PRICE_COLUMN,
    horizon=FORECAST_HORIZON,
    n_simulations=N_SIMULATIONS,
    seed=PROB_UP_SEED,
)
elapsed = time.time() - t0
print(f"Done in {elapsed:.1f}s")
print()

n_scored = df["Prob_Up"].notna().sum()
print(f"Prob_Up computed for {n_scored} / {len(df)} rows "
      f"({len(df) - n_scored} NaN during warm-up)")
print("Note: Prob_Up only needs Return/Rolling_Mean/Rolling_Volatility "
      f"(warm up after {ROLLING_WINDOW} rows), not MA{MA_LONG} -- so it "
      f"warms up sooner than the full dropna() row from Phase 3 "
      f"({len(df) - len(warm)} rows).")
print()

print("Prob_Up summary statistics:")
print(df["Prob_Up"].describe())
print()

# Sanity check: Prob_Up should move with the SIGN of Rolling_Mean --
# a positive drift should push more simulated paths above the start price.
scored = df.dropna(subset=["Prob_Up", "Rolling_Mean"])
agreement = (
    (scored["Rolling_Mean"] > 0) == (scored["Prob_Up"] > 0.5)
).mean()
print(f"Sanity check -- sign(Rolling_Mean) agrees with (Prob_Up > 50%) "
      f"on {agreement:.1%} of scored rows")

# ---------------------------------------------------------------------------
# Verification plot: price vs Prob_Up over time
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})

ax1.plot(df["Date"], df[PRICE_COLUMN], label=PRICE_COLUMN, linewidth=1.0)
ax1.set_ylabel("Price")
ax1.set_title(f"Price vs Monte Carlo P(price up in {FORECAST_HORIZON}d)")
ax1.legend()

ax2.plot(df["Date"], df["Prob_Up"], color="darkorange", linewidth=0.8)
ax2.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax2.set_ylabel("Prob_Up")
ax2.set_xlabel("Date")

plt.savefig("plots/prob_up_history.png")
plt.close()

print("Saved plot -> plots/prob_up_history.png")

# ---------------------------------------------------------------------------
# Phase 6: BUY / SELL / HOLD signal engine.
#
# Combines Prob_Up (Monte Carlo), MA trend (Price vs MA_short, MA_short vs
# MA_long), and VWAP (Price vs VWAP) into one score per day, using only
# values already known at that day's close. See src/signals.py for the
# scoring logic and why it uses a symmetric +/-1 per condition instead of
# the spec's "+1 only if bullish" sketch.
# ---------------------------------------------------------------------------
df = generate_signals(
    df,
    price_col=PRICE_COLUMN,
    ma_short_col=f"MA{MA_SHORT}",
    ma_long_col=f"MA{MA_LONG}",
    buy_prob_threshold=BUY_PROBABILITY_THRESHOLD,
    sell_prob_threshold=SELL_PROBABILITY_THRESHOLD,
    buy_score_threshold=BUY_SCORE_THRESHOLD,
    sell_score_threshold=SELL_SCORE_THRESHOLD,
)

print()
print("Signal counts (includes warm-up rows, which are forced to HOLD):")
print(df["Signal"].value_counts())
print()

scored_signals = df.dropna(subset=["Score"])
print(f"Signal counts on the {len(scored_signals)} fully-scored rows:")
print(scored_signals["Signal"].value_counts())
print()

print("Score distribution (fully-scored rows only):")
print(scored_signals["Score"].describe())
print()

print("Example BUY row:")
example_buy = scored_signals[scored_signals["Signal"] == "BUY"].iloc[0]
print(f"  {example_buy['Date'].date()} : {example_buy['Reason']}")
print()

print("Example SELL row:")
sell_rows = scored_signals[scored_signals["Signal"] == "SELL"]
if len(sell_rows) > 0:
    example_sell = sell_rows.iloc[0]
    print(f"  {example_sell['Date'].date()} : {example_sell['Reason']}")
else:
    print("  (no SELL rows fired with current thresholds)")
print()

print("Example HOLD row:")
example_hold = scored_signals[scored_signals["Signal"] == "HOLD"].iloc[0]
print(f"  {example_hold['Date'].date()} : {example_hold['Reason']}")

# ---------------------------------------------------------------------------
# Verification plot: price + MA20 + MA50 + VWAP + BUY/SELL markers
# ---------------------------------------------------------------------------
buy_points = scored_signals[scored_signals["Signal"] == "BUY"]
sell_points = scored_signals[scored_signals["Signal"] == "SELL"]

plt.figure(figsize=(16, 7))
plt.plot(df["Date"], df[PRICE_COLUMN], label=PRICE_COLUMN, linewidth=1.0, color="black")
plt.plot(df["Date"], df[f"MA{MA_SHORT}"], label=f"MA{MA_SHORT}", linewidth=1.0)
plt.plot(df["Date"], df[f"MA{MA_LONG}"], label=f"MA{MA_LONG}", linewidth=1.0)
plt.plot(df["Date"], df["VWAP"], label="VWAP", linestyle="--", linewidth=0.8, alpha=0.7)
plt.scatter(buy_points["Date"], buy_points[PRICE_COLUMN],
            marker="^", color="green", s=40, label="BUY", zorder=5)
plt.scatter(sell_points["Date"], sell_points[PRICE_COLUMN],
            marker="v", color="red", s=40, label="SELL", zorder=5)
plt.title("Signal Engine Verification: Price, MA, VWAP, BUY/SELL Signals")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.savefig("plots/signals_check.png")
plt.close()

print()
print("Saved plot -> plots/signals_check.png")

# ---------------------------------------------------------------------------
# Phase 7: Portfolio backtest.
#
# Executes NEXT-DAY at Adj Open -- Signal_t is only knowable after day t's
# close, so it can't be acted on at day t's own price. See portfolio.py for
# the full reasoning and the exact trading rule (buy-if-flat / sell-if-
# holding / otherwise no action -- no leverage, no shorting).
# ---------------------------------------------------------------------------
backtest = run_backtest(
    df,
    signal_col="Signal",
    mark_price_col=PRICE_COLUMN,
    execution_price_col=EXECUTION_PRICE_COLUMN,
    initial_capital=INITIAL_CAPITAL,
    transaction_cost_pct=TRANSACTION_COST_PCT,
)
df = pd.concat([df, backtest], axis=1)

print()
print(f"Backtest complete. Initial capital: {INITIAL_CAPITAL:,.2f}")
print()

trades = df[df["Trade"] != ""]
print(f"Total trades executed: {len(trades)} "
      f"({(trades['Trade'] == 'BUY').sum()} buys, "
      f"{(trades['Trade'] == 'SELL').sum()} sells)")
print()

print("First 5 trades:")
print(trades[["Date", "Trade", "Trade_Price", "Shares", "Cash"]].head())
print()

print("Last 5 trades:")
print(trades[["Date", "Trade", "Trade_Price", "Shares", "Cash"]].tail())
print()

final_row = df.iloc[-1]
print(f"Final date            : {final_row['Date'].date()}")
print(f"Final cash            : {final_row['Cash']:,.2f}")
print(f"Final shares held     : {final_row['Shares']:.0f}")
print(f"Final holdings value  : {final_row['Holdings_Value']:,.2f}")
print(f"Final portfolio value : {final_row['Portfolio_Value']:,.2f}")
print(f"Net profit            : {final_row['Portfolio_Value'] - INITIAL_CAPITAL:,.2f}")
print(f"Total return           : "
      f"{(final_row['Portfolio_Value'] / INITIAL_CAPITAL - 1):.2%}")

# ---------------------------------------------------------------------------
# Verification plot: portfolio value over time + buy/sell execution points
# ---------------------------------------------------------------------------
buy_trades = trades[trades["Trade"] == "BUY"]
sell_trades = trades[trades["Trade"] == "SELL"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1]})

ax1.plot(df["Date"], df[PRICE_COLUMN], label=PRICE_COLUMN, linewidth=1.0, color="black")
ax1.scatter(buy_trades["Date"], buy_trades["Trade_Price"],
            marker="^", color="green", s=45, label="BUY (executed)", zorder=5)
ax1.scatter(sell_trades["Date"], sell_trades["Trade_Price"],
            marker="v", color="red", s=45, label="SELL (executed)", zorder=5)
ax1.set_ylabel("Price")
ax1.set_title("Phase 7 Backtest Verification: Executed Trades vs Portfolio Value")
ax1.legend()

ax2.plot(df["Date"], df["Portfolio_Value"], color="navy", linewidth=1.2)
ax2.axhline(INITIAL_CAPITAL, color="black", linestyle="--", linewidth=1, label="Initial capital")
ax2.set_ylabel("Portfolio Value")
ax2.set_xlabel("Date")
ax2.legend()

plt.savefig("plots/backtest_check.png")
plt.close()

print()
print("Saved plot -> plots/backtest_check.png")

# ---------------------------------------------------------------------------
# Phase 8: Performance metrics.
#
# Daily_Return, Cumulative_Return, Running_Peak and Drawdown are computed
# from the Portfolio_Value series produced by Phase 7 -- available at
# every point in the backtest, not just at the end. See src/metrics.py;
# these functions are written to work on ANY portfolio value series so
# Phase 10 can reuse them for the Buy & Hold benchmark too.
# ---------------------------------------------------------------------------
perf = summarize_performance(
    df["Portfolio_Value"], INITIAL_CAPITAL, dates=df["Date"], label="Strategy"
)

df["Daily_Return"] = perf["daily_returns"]
df["Cumulative_Return"] = perf["cumulative_return"]
df["Running_Peak"] = perf["running_peak"]
df["Drawdown"] = perf["drawdown"]

print()
print("Performance summary:")
print(f"  Initial capital   : {perf['initial_capital']:,.2f}")
print(f"  Final value       : {perf['final_value']:,.2f}")
print(f"  Net profit        : {perf['net_profit']:,.2f}")
print(f"  Total return      : {perf['total_return']:.2%}")
print(f"  Max drawdown      : {perf['max_drawdown']:.2%} "
      f"(on {perf['max_drawdown_date'].date()})")
print()

print("Daily_Return summary statistics:")
print(df["Daily_Return"].describe())

# ---------------------------------------------------------------------------
# Verification plot: cumulative return + drawdown over time
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1]})

ax1.plot(df["Date"], df["Cumulative_Return"], color="navy", linewidth=1.2)
ax1.axhline(0, color="black", linestyle="--", linewidth=1)
ax1.set_ylabel("Cumulative Return")
ax1.set_title("Phase 8: Strategy Cumulative Return and Drawdown")
ax1.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

ax2.fill_between(df["Date"], df["Drawdown"], 0, color="crimson", alpha=0.4)
ax2.plot(df["Date"], df["Drawdown"], color="crimson", linewidth=0.8)
ax2.set_ylabel("Drawdown")
ax2.set_xlabel("Date")
ax2.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

plt.savefig("plots/metrics_check.png")
plt.close()

print()
print("Saved plot -> plots/metrics_check.png")

# ---------------------------------------------------------------------------
# Phase 9: Main strategy visualization (src/visualization.py).
#
# These are the actual Objective 2/3 deliverable charts, built through
# reusable functions rather than the ad hoc plotting inlined in each
# phase above. The per-phase plots (indicators_check.png, signals_check.png,
# etc.) stay as-is -- they're diagnostic snapshots from when each module
# was first verified, and signals_check.png in particular shows something
# different (every raw Signal) from strategy_overview.png below (only
# EXECUTED trades).
#
# plot_portfolio_value / plot_drawdown accept an optional benchmark
# column -- left unset here since Buy & Hold doesn't exist until Phase 10,
# which will call these same functions again with the benchmark supplied.
# ---------------------------------------------------------------------------
plot_strategy_overview(
    df,
    price_col=PRICE_COLUMN,
    ma_short_col=f"MA{MA_SHORT}",
    ma_long_col=f"MA{MA_LONG}",
    vwap_col="VWAP",
)
plot_portfolio_value(df, initial_capital=INITIAL_CAPITAL)
plot_drawdown(df)

print()
print("Saved plot -> plots/strategy_overview.png")
print("Saved plot -> plots/portfolio_value.png")
print("Saved plot -> plots/drawdown.png")

# ---------------------------------------------------------------------------
# Phase 10: Buy & Hold benchmark comparison.
#
# run_buy_and_hold enters fully on day 0 of the WHOLE dataset (not the
# strategy's later warm-up-complete day) and never trades again -- see
# portfolio.py for why that's the fair comparison, not a bug. Reuses
# metrics.summarize_performance, the same function that scored the
# strategy, so the two sets of numbers are computed identically.
# ---------------------------------------------------------------------------
bh = run_buy_and_hold(
    df,
    mark_price_col=PRICE_COLUMN,
    execution_price_col=EXECUTION_PRICE_COLUMN,
    initial_capital=INITIAL_CAPITAL,
)
df["BH_Portfolio_Value"] = bh["Portfolio_Value"]

bh_perf = summarize_performance(
    df["BH_Portfolio_Value"], INITIAL_CAPITAL, dates=df["Date"], label="Buy & Hold"
)
df["BH_Cumulative_Return"] = bh_perf["cumulative_return"]
df["BH_Drawdown"] = bh_perf["drawdown"]

print()
print(f"{'Metric':<16}{'Strategy':>18}{'Buy & Hold':>18}")
print(f"{'Final Value':<16}{perf['final_value']:>18,.2f}{bh_perf['final_value']:>18,.2f}")
print(f"{'Net Profit':<16}{perf['net_profit']:>18,.2f}{bh_perf['net_profit']:>18,.2f}")
print(f"{'Total Return':<16}{perf['total_return']:>18.2%}{bh_perf['total_return']:>18.2%}")
print(f"{'Max Drawdown':<16}{perf['max_drawdown']:>18.2%}{bh_perf['max_drawdown']:>18.2%}")
print()

return_gap = perf["total_return"] - bh_perf["total_return"]
better = "outperformed" if return_gap > 0 else "underperformed"
print(f"Strategy {better} Buy & Hold by {abs(return_gap):.2%} total return "
      f"over this period.")

# ---------------------------------------------------------------------------
# Comparison plots: strategy vs Buy & Hold, reusing the Phase 9 functions
# with the benchmark columns now supplied.
# ---------------------------------------------------------------------------
plot_portfolio_value(
    df, benchmark_col="BH_Portfolio_Value", initial_capital=INITIAL_CAPITAL,
    save_path="plots/portfolio_vs_benchmark.png",
)
plot_drawdown(
    df, benchmark_drawdown_col="BH_Drawdown",
    save_path="plots/drawdown_vs_benchmark.png",
)

print()
print("Saved plot -> plots/portfolio_vs_benchmark.png")
print("Saved plot -> plots/drawdown_vs_benchmark.png")
