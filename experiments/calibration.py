"""
Day 1 -- calibration plot: does Prob_Up mean anything?

For every historical day, Prob_Up is a MODEL's stated probability that
price will be higher `horizon` days later. This script checks that claim
against what ACTUALLY happened: bin days by their Prob_Up, and for each
bin compute the empirical fraction of days that really did finish higher.
A well-calibrated model sits on the diagonal (bin says 70% -> ~70% of
those days really went up).

IMPORTANT -- this is an evaluation tool, not a trading signal. It looks
`horizon` days into the future ON PURPOSE, to grade the model against
reality. That is not the same as the look-ahead bias this project
otherwise guards against in the actual trading logic (signals.py,
portfolio.py) -- no future information is used to decide a trade here,
only to check afterwards whether the model's probabilities were honest.

Run with:
    python experiments/calibration.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import PipelineConfig, build_features

DATA_PATH = "data/sample_stock_2013_2023.csv"
N_BINS = 10


def add_actual_outcome(df, price_col, horizon):
    """
    Actual_Up_t = True if price `horizon` trading days after t is higher
    than price at t. Uses .shift(-horizon), i.e. genuinely reads the
    future -- correct and intentional here (see module docstring), wrong
    anywhere near the trading logic itself.
    """
    future_price = df[price_col].shift(-horizon)
    df = df.copy()
    is_up = (future_price > df[price_col]).astype(float)
    df["Actual_Up"] = np.where(future_price.isna(), np.nan, is_up)
    return df


def calibration_table(df, n_bins=N_BINS):
    scored = df.dropna(subset=["Prob_Up", "Actual_Up"]).copy()
    scored["bin"] = pd.cut(scored["Prob_Up"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)

    table = scored.groupby("bin", observed=True).agg(
        n=("Actual_Up", "size"),
        mean_predicted=("Prob_Up", "mean"),
        actual_fraction_up=("Actual_Up", "mean"),
    ).reset_index()

    # Binomial standard error on the empirical fraction, for error bars.
    p = table["actual_fraction_up"]
    n = table["n"]
    table["se"] = np.sqrt(p * (1 - p) / n)
    return scored, table


def main():
    os.makedirs("plots", exist_ok=True)
    config = PipelineConfig()
    df = build_features(DATA_PATH, config)
    df = add_actual_outcome(df, config.price_column, config.forecast_horizon)

    scored, table = calibration_table(df)

    print("=" * 70)
    print("Calibration table: predicted Prob_Up bin vs actual outcome")
    print("=" * 70)
    print(table.to_string(index=False))
    print()

    # Overall calibration error (mean absolute gap between prediction and reality)
    calib_error = (table["mean_predicted"] - table["actual_fraction_up"]).abs()
    weighted_calib_error = (calib_error * table["n"]).sum() / table["n"].sum()
    print(f"Sample-weighted mean |predicted - actual| across bins: {weighted_calib_error:.3f}")
    print()

    # The specific claim worth checking explicitly: low-Prob_Up days.
    low = scored[scored["Prob_Up"] <= 0.30]
    if len(low) > 0:
        actual_up_rate = low["Actual_Up"].mean()
        print(f"Days where model said Prob_Up <= 0.30 (n={len(low)}): "
              f"actually rose {actual_up_rate:.1%} of the time.")
        if actual_up_rate > 0.5:
            print("This is the inversion the model produces at its most bearish: a low")
            print("Prob_Up means recent weakness relative to volatility, and short-horizon")
            print("returns here mean-revert -- so the model is most wrong exactly where")
            print("it is most confident on the downside.")
    print()

    plt.figure(figsize=(7, 7))
    plt.errorbar(
        table["mean_predicted"], table["actual_fraction_up"],
        yerr=table["se"], fmt="o-", capsize=3, label="Observed calibration",
    )
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.xlabel("Model Prob_Up (bin mean)")
    plt.ylabel(f"Actual fraction that rose over the next {config.forecast_horizon} days")
    plt.title("Calibration: model probability vs realized outcome")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.gca().set_aspect("equal")
    plt.savefig("plots/calibration.png")
    plt.close()
    print("Saved plot -> plots/calibration.png")


if __name__ == "__main__":
    main()
