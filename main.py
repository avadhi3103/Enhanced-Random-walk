import os
import time
import numpy as np
import matplotlib.pyplot as plt

from pipeline import PipelineConfig, run_pipeline
from src.random_walk import simulate_monte_carlo_paths, summarize_simulation
from src.visualization import plot_strategy_overview, plot_portfolio_value, plot_drawdown

# ---------------------------------------------------------------------------
# Configuration -- change these to point at a different stock / parameters.
# Nothing below this block should ever reference a specific ticker.
# ---------------------------------------------------------------------------
DATA_PATH = "data/sample_ohlcv.csv"
MC_DEMO_SEED = 42  # reproducibility for the one-off Phase 4 demo only

config = PipelineConfig()  # published defaults -- see pipeline.py for every field

os.makedirs("plots", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

plt.style.use("ggplot")

# ---------------------------------------------------------------------------
# Run the shared pipeline (Phases 1, 2, 5, 6, 7, 8, 10 -- see pipeline.py).
# Everything below this is presentation: printing, verification, and plots
# specific to the CLI. app.py does the equivalent for the Streamlit UI, and
# both call this exact same function so results can never silently drift
# apart between the two.
# ---------------------------------------------------------------------------
t0 = time.time()
result = run_pipeline(DATA_PATH, config)
elapsed = time.time() - t0
df = result.df
perf = result.perf
bh_perf = result.bh_perf

print(f"Pipeline complete in {elapsed:.1f}s.")
print()

# ---------------------------------------------------------------------------
# Phase 3: Verify indicators
# ---------------------------------------------------------------------------
print("Columns:", df.columns.tolist())
print()

print("First 5 rows (raw, before any indicator has warmed up):")
print(df.head())
print()

print(f"First fully warmed-up row (all of Return, MA{config.ma_long}, "
      f"Rolling_Mean/Volatility, VWAP populated):")
warm = df.dropna(subset=["Return", f"MA{config.ma_short}", f"MA{config.ma_long}",
                          "Rolling_Mean", "Rolling_Volatility", "VWAP"])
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

plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df[config.price_column], label=config.price_column, linewidth=1.2)
plt.plot(df["Date"], df[f"MA{config.ma_short}"], label=f"MA{config.ma_short}")
plt.plot(df["Date"], df[f"MA{config.ma_long}"], label=f"MA{config.ma_long}")
plt.plot(df["Date"], df["VWAP"], label=f"VWAP ({config.rolling_window}d approx)", linestyle="--")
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
# This uses mu_t/sigma_t from the LAST available row only (already computed
# by run_pipeline), purely to prove the engine works and looks sane. Phase 5
# (the full historical Prob_Up loop) already happened inside run_pipeline.
# ---------------------------------------------------------------------------
current_date = df["Date"].iloc[-1]
current_price = df[config.price_column].iloc[-1]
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
    horizon=config.forecast_horizon,
    n_simulations=config.n_simulations,
    rng=MC_DEMO_SEED,
)
summary = summarize_simulation(paths, start_price=current_price)

print(f"  Mean final price ({config.forecast_horizon}d)  : {summary['mean_final_price']:.2f}")
print(f"  Median final price         : {summary['median_final_price']:.2f}")
print(f"  5th-95th pct final price   : "
      f"[{summary['q05_final_price']:.2f}, {summary['q95_final_price']:.2f}]")
print(f"  P(price up)                : {summary['prob_up']:.2%}")
print(f"  P(price down)              : {summary['prob_down']:.2%}")

days_axis = np.arange(config.forecast_horizon + 1)
q05 = np.quantile(paths, 0.05, axis=0)
q25 = np.quantile(paths, 0.25, axis=0)
q75 = np.quantile(paths, 0.75, axis=0)
q95 = np.quantile(paths, 0.95, axis=0)
mean_path = paths.mean(axis=0)

plt.figure(figsize=(10, 6))
sample = paths[:200].T
plt.plot(days_axis, sample, color="gray", alpha=0.06, linewidth=0.8)
plt.fill_between(days_axis, q05, q95, color="steelblue", alpha=0.15, label="5th-95th pct")
plt.fill_between(days_axis, q25, q75, color="steelblue", alpha=0.30, label="25th-75th pct")
plt.plot(days_axis, mean_path, color="navy", linewidth=2, label="Mean path")
plt.axhline(current_price, color="black", linestyle="--", linewidth=1, label="Start price")
plt.title(f"Monte Carlo Simulation ({config.n_simulations} paths, {config.forecast_horizon}-day horizon)\n"
          f"as of {current_date.date()}")
plt.xlabel("Trading Days Ahead")
plt.ylabel("Price")
plt.legend()
plt.savefig("plots/monte_carlo_demo.png")
plt.close()

print("Saved Monte Carlo demo plot -> plots/monte_carlo_demo.png")

# ---------------------------------------------------------------------------
# Phase 5: Historical Prob_Up -- already computed by run_pipeline. Verify it.
# ---------------------------------------------------------------------------
n_scored = df["Prob_Up"].notna().sum()
print()
print(f"Prob_Up computed for {n_scored} / {len(df)} rows "
      f"({len(df) - n_scored} NaN during warm-up)")
print("Note: Prob_Up only needs Return/Rolling_Mean/Rolling_Volatility "
      f"(warm up after {config.rolling_window} rows), not MA{config.ma_long} -- so it "
      f"warms up sooner than the full dropna() row from Phase 3 "
      f"({len(df) - len(warm)} rows).")
print()

print("Prob_Up summary statistics:")
print(df["Prob_Up"].describe())
print()

scored = df.dropna(subset=["Prob_Up", "Rolling_Mean"])
agreement = ((scored["Rolling_Mean"] > 0) == (scored["Prob_Up"] > 0.5)).mean()
print(f"Sanity check -- sign(Rolling_Mean) agrees with (Prob_Up > 50%) "
      f"on {agreement:.1%} of scored rows")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})
ax1.plot(df["Date"], df[config.price_column], label=config.price_column, linewidth=1.0)
ax1.set_ylabel("Price")
ax1.set_title(f"Price vs Monte Carlo P(price up in {config.forecast_horizon}d)")
ax1.legend()
ax2.plot(df["Date"], df["Prob_Up"], color="darkorange", linewidth=0.8)
ax2.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax2.set_ylabel("Prob_Up")
ax2.set_xlabel("Date")
plt.savefig("plots/prob_up_history.png")
plt.close()

print("Saved plot -> plots/prob_up_history.png")

# ---------------------------------------------------------------------------
# Phase 6: Signals -- already computed by run_pipeline. Verify it.
# ---------------------------------------------------------------------------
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

buy_points = scored_signals[scored_signals["Signal"] == "BUY"]
sell_points = scored_signals[scored_signals["Signal"] == "SELL"]

plt.figure(figsize=(16, 7))
plt.plot(df["Date"], df[config.price_column], label=config.price_column, linewidth=1.0, color="black")
plt.plot(df["Date"], df[f"MA{config.ma_short}"], label=f"MA{config.ma_short}", linewidth=1.0)
plt.plot(df["Date"], df[f"MA{config.ma_long}"], label=f"MA{config.ma_long}", linewidth=1.0)
plt.plot(df["Date"], df["VWAP"], label="VWAP", linestyle="--", linewidth=0.8, alpha=0.7)
plt.scatter(buy_points["Date"], buy_points[config.price_column],
            marker="^", color="green", s=40, label="BUY", zorder=5)
plt.scatter(sell_points["Date"], sell_points[config.price_column],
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
# Phase 7: Backtest -- already computed by run_pipeline. Verify it.
# ---------------------------------------------------------------------------
print()
print(f"Backtest complete. Initial capital: {config.initial_capital:,.2f}")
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
print(f"Net profit            : {final_row['Portfolio_Value'] - config.initial_capital:,.2f}")
print(f"Total return           : "
      f"{(final_row['Portfolio_Value'] / config.initial_capital - 1):.2%}")

buy_trades = trades[trades["Trade"] == "BUY"]
sell_trades = trades[trades["Trade"] == "SELL"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1]})
ax1.plot(df["Date"], df[config.price_column], label=config.price_column, linewidth=1.0, color="black")
ax1.scatter(buy_trades["Date"], buy_trades["Trade_Price"],
            marker="^", color="green", s=45, label="BUY (executed)", zorder=5)
ax1.scatter(sell_trades["Date"], sell_trades["Trade_Price"],
            marker="v", color="red", s=45, label="SELL (executed)", zorder=5)
ax1.set_ylabel("Price")
ax1.set_title("Phase 7 Backtest Verification: Executed Trades vs Portfolio Value")
ax1.legend()
ax2.plot(df["Date"], df["Portfolio_Value"], color="navy", linewidth=1.2)
ax2.axhline(config.initial_capital, color="black", linestyle="--", linewidth=1, label="Initial capital")
ax2.set_ylabel("Portfolio Value")
ax2.set_xlabel("Date")
ax2.legend()
plt.savefig("plots/backtest_check.png")
plt.close()

print()
print("Saved plot -> plots/backtest_check.png")

# ---------------------------------------------------------------------------
# Phase 8: Metrics -- already computed by run_pipeline. Verify it.
# ---------------------------------------------------------------------------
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
# ---------------------------------------------------------------------------
plot_strategy_overview(
    df, price_col=config.price_column,
    ma_short_col=f"MA{config.ma_short}", ma_long_col=f"MA{config.ma_long}",
    vwap_col="VWAP",
)
plot_portfolio_value(df, initial_capital=config.initial_capital)
plot_drawdown(df)

print()
print("Saved plot -> plots/strategy_overview.png")
print("Saved plot -> plots/portfolio_value.png")
print("Saved plot -> plots/drawdown.png")

# ---------------------------------------------------------------------------
# Phase 10: Buy & Hold benchmark -- already computed by run_pipeline.
# ---------------------------------------------------------------------------
print()
def _fmt(value, kind):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if kind == "money":
        return f"{value:,.2f}"
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.2f}"


comparison_rows = [
    ("Final Value", "final_value", "money"),
    ("Net Profit", "net_profit", "money"),
    ("Total Return", "total_return", "pct"),
    ("CAGR", "cagr", "pct"),
    ("Ann. Volatility", "annual_volatility", "pct"),
    ("Sharpe", "sharpe", "ratio"),
    ("Sortino", "sortino", "ratio"),
    ("Max Drawdown", "max_drawdown", "pct"),
    ("Calmar", "calmar", "ratio"),
    ("Trades", "n_trades", "int"),
    ("Win Rate (RT)", "win_rate", "pct"),
    ("Time in Market", "time_in_market", "pct"),
]
print(f"Risk-free rate: {config.risk_free_rate:.2%} | "
      f"Transaction cost: {config.transaction_cost_pct:.2%} per side")
print(f"{'Metric':<16}{'Strategy':>18}{'Buy & Hold':>18}")
for name, key, kind in comparison_rows:
    print(f"{name:<16}{_fmt(perf[key], kind):>18}{_fmt(bh_perf[key], kind):>18}")
print(f"(Win rate is over {perf['round_trips']} completed round trips; "
      f"Buy & Hold has no round trips.)")
print()

return_gap = perf["total_return"] - bh_perf["total_return"]
better = "outperformed" if return_gap > 0 else "underperformed"
print(f"Strategy {better} Buy & Hold by {abs(return_gap):.2%} total return "
      f"over this period.")

plot_portfolio_value(
    df, benchmark_col="BH_Portfolio_Value", initial_capital=config.initial_capital,
    save_path="plots/portfolio_vs_benchmark.png",
)
plot_drawdown(
    df, benchmark_drawdown_col="BH_Drawdown",
    save_path="plots/drawdown_vs_benchmark.png",
)

print()
print("Saved plot -> plots/portfolio_vs_benchmark.png")
print("Saved plot -> plots/drawdown_vs_benchmark.png")
