import matplotlib.pyplot as plt


def plot_strategy_overview(df, price_col, ma_short_col, ma_long_col,
                            vwap_col="VWAP", trade_col="Trade",
                            trade_price_col="Trade_Price",
                            save_path="plots/strategy_overview.png"):
    """
    Main strategy chart (Objective 2 in the spec): price, short/long MA,
    VWAP, and BUY/SELL markers.

    Markers are placed at EXECUTED trades (Trade/Trade_Price from
    portfolio.py), not at every day Signal == BUY/SELL. Signals fire far
    more often than trades execute -- e.g. a BUY signal on a day we're
    already holding is a no-op (see signals.py / portfolio.py). Marking
    every signal would visually overstate how often the strategy acted;
    marking executions shows where it actually entered and exited.
    """
    trades = df[df[trade_col] != ""]
    buys = trades[trades[trade_col] == "BUY"]
    sells = trades[trades[trade_col] == "SELL"]

    plt.figure(figsize=(16, 7))
    plt.plot(df["Date"], df[price_col], label=price_col, color="black", linewidth=1.0)
    plt.plot(df["Date"], df[ma_short_col], label=ma_short_col, linewidth=1.0)
    plt.plot(df["Date"], df[ma_long_col], label=ma_long_col, linewidth=1.0)
    plt.plot(df["Date"], df[vwap_col], label="VWAP", linestyle="--", linewidth=0.8, alpha=0.7)
    plt.scatter(buys["Date"], buys[trade_price_col], marker="^", color="green",
                s=60, label="BUY (executed)", zorder=5)
    plt.scatter(sells["Date"], sells[trade_price_col], marker="v", color="red",
                s=60, label="SELL (executed)", zorder=5)
    plt.title("Enhanced Random Walk Strategy: Price, Moving Averages, VWAP, Trades")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


def plot_portfolio_value(df, portfolio_col="Portfolio_Value", benchmark_col=None,
                          benchmark_label="Buy & Hold", initial_capital=None,
                          save_path="plots/portfolio_value.png"):
    """
    Portfolio value over time. Pass benchmark_col (e.g. Phase 10's Buy &
    Hold equity curve column) to overlay it for direct comparison;
    omit it to plot the strategy alone.
    """
    plt.figure(figsize=(16, 6))
    plt.plot(df["Date"], df[portfolio_col], label="Strategy", color="navy", linewidth=1.2)
    if benchmark_col is not None:
        plt.plot(df["Date"], df[benchmark_col], label=benchmark_label,
                 color="gray", linewidth=1.2, linestyle="--")
    if initial_capital is not None:
        plt.axhline(initial_capital, color="black", linestyle=":", linewidth=1,
                    label="Initial capital")
    plt.title("Portfolio Value Over Time")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


def plot_drawdown(df, drawdown_col="Drawdown", benchmark_drawdown_col=None,
                   benchmark_label="Buy & Hold", save_path="plots/drawdown.png"):
    """
    Drawdown over time (<= 0 by construction -- see metrics.py). Pass
    benchmark_drawdown_col to overlay a benchmark's drawdown for
    comparison, e.g. Phase 10's Buy & Hold drawdown.
    """
    plt.figure(figsize=(16, 5))
    plt.fill_between(df["Date"], df[drawdown_col], 0, color="crimson", alpha=0.35)
    plt.plot(df["Date"], df[drawdown_col], color="crimson", linewidth=0.8, label="Strategy")
    if benchmark_drawdown_col is not None:
        plt.plot(df["Date"], df[benchmark_drawdown_col], color="gray",
                 linewidth=0.8, linestyle="--", label=benchmark_label)
        plt.legend()
    plt.title("Drawdown Over Time")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.gca().yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    plt.savefig(save_path)
    plt.close()
