"""
Day 1 -- prove the Monte Carlo Prob_Up is a noisy estimate of a closed form.

Under this project's own model (each day's log return ~ N(mu, sigma^2),
days independent), the h-day cumulative log return is N(h*mu, h*sigma^2), so:

    Prob_Up = P(sum of h returns > 0) = Phi(sqrt(h) * mu / sigma)

Derivation (do this by hand too -- see README "Closed-form derivation"):
sum of h i.i.d. N(mu, sigma^2) draws ~ N(h*mu, h*sigma^2). Standardizing,
P(sum > 0) = P(Z > -sqrt(h)*mu/sigma) = Phi(sqrt(h)*mu/sigma).

This script:
1. Compares the full historical Prob_Up series (Monte Carlo,
   src/random_walk.compute_historical_prob_up) against this closed form,
   row by row, and reports the residual statistics against the
   theoretical Monte Carlo standard error.
2. For one representative day, runs the simulation at increasing path
   counts and shows the estimate converging to the closed form as n grows,
   with the residual shrinking roughly as 1/sqrt(n) -- the signature of
   sampling error, not model error.

Run with:
    python experiments/verify_closed_form.py
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import PipelineConfig, build_features
from src.random_walk import simulate_monte_carlo_paths

DATA_PATH = "data/sample_stock_2013_2023.csv"


def closed_form_prob_up(mu, sigma, horizon):
    """Phi(sqrt(h) * mu / sigma). Uses math.erf so this has no scipy dependency."""
    z = math.sqrt(horizon) * mu / sigma
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def part1_full_history_residuals(df, config):
    print("=" * 70)
    print("Part 1: Prob_Up (Monte Carlo) vs closed form, every historical day")
    print("=" * 70)

    scored = df.dropna(subset=["Prob_Up", "Rolling_Mean", "Rolling_Volatility"]).copy()
    scored["Prob_Up_ClosedForm"] = scored.apply(
        lambda r: closed_form_prob_up(r["Rolling_Mean"], r["Rolling_Volatility"], config.forecast_horizon),
        axis=1,
    )
    resid = scored["Prob_Up"] - scored["Prob_Up_ClosedForm"]
    corr = scored["Prob_Up"].corr(scored["Prob_Up_ClosedForm"])
    mae = resid.abs().mean()
    resid_std = resid.std()
    mc_se = math.sqrt(0.25 / config.n_simulations)

    print(f"n rows scored          = {len(scored)}")
    print(f"correlation            = {corr:.4f}")
    print(f"mean absolute error    = {mae:.4f}")
    print(f"residual std           = {resid_std:.4f}")
    print(f"theoretical MC SE (p=0.5, n={config.n_simulations}) = {mc_se:.4f}")
    print()
    if resid_std <= mc_se * 1.15:
        print("CONCLUSION: residual std matches theoretical Monte Carlo sampling")
        print("error. The 1000-path simulation is not adding information beyond")
        print("the closed form -- it is adding noise on top of it.")
    else:
        print("CONCLUSION: residual std EXCEEDS theoretical MC sampling error --")
        print("that would mean a real discrepancy between simulation and closed")
        print("form, not just noise. Do not trust either until this is explained.")
    return scored


def part2_convergence(df, config):
    print()
    print("=" * 70)
    print("Part 2: convergence of the Monte Carlo estimate as n_simulations grows")
    print("=" * 70)

    row = df.dropna(subset=["Rolling_Mean", "Rolling_Volatility"]).iloc[-1]
    price = row[config.price_column]
    mu = row["Rolling_Mean"]
    sigma = row["Rolling_Volatility"]
    true_prob = closed_form_prob_up(mu, sigma, config.forecast_horizon)

    print(f"Reference day: {row['Date'].date()}  mu={mu:.6f}  sigma={sigma:.6f}")
    print(f"Closed-form Prob_Up = {true_prob:.4f}")
    print()

    n_values = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
    residuals = []
    rng = np.random.default_rng(123)  # one persistent generator across all n
    for n in n_values:
        paths = simulate_monte_carlo_paths(
            start_price=price, mu=mu, sigma=sigma,
            horizon=config.forecast_horizon, n_simulations=n, rng=rng,
        )
        mc_prob = (paths[:, -1] > price).mean()
        resid = abs(mc_prob - true_prob)
        residuals.append(resid)
        print(f"  n={n:>7}  MC_Prob_Up={mc_prob:.4f}  |residual|={resid:.4f}")

    n_arr = np.array(n_values, dtype=float)
    resid_arr = np.array(residuals)
    # avoid log(0) if a residual happens to land exactly on zero
    resid_arr = np.where(resid_arr == 0, 1e-6, resid_arr)
    reference = resid_arr[0] * np.sqrt(n_arr[0] / n_arr)

    plt.figure(figsize=(9, 6))
    plt.loglog(n_arr, resid_arr, "o-", label="Observed |MC - closed form|")
    plt.loglog(n_arr, reference, "--", color="gray", label="1/sqrt(n) reference")
    plt.axvline(1000, color="crimson", linestyle=":", label="Project default (n=1000)")
    plt.xlabel("Number of simulated paths (n)")
    plt.ylabel("|Monte Carlo estimate - closed form|")
    plt.title("Monte Carlo convergence to the closed form (log-log)")
    plt.legend()
    plt.savefig("plots/closed_form_convergence.png")
    plt.close()
    print()
    print("Saved plot -> plots/closed_form_convergence.png")


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)
    config = PipelineConfig()
    df = build_features(DATA_PATH, config)
    part1_full_history_residuals(df, config)
    part2_convergence(df, config)
