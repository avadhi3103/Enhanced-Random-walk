"""
Day 1 -- how much does the backtest result depend on the random seed alone?

Runs the full pipeline (identical data, identical config, identical
thresholds) across 20 different Monte Carlo seeds and reports the spread
in total return, trade count, and how many of the 2,470 scored signals
differ from the seed=123 baseline published elsewhere in this repo.

This turns "my strategy returned 28.70%" into "my strategy returns
somewhere in an N-point band depending on the RNG" -- the second one is
the honest claim.

Run with:
    python experiments/seed_sweep.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import PipelineConfig, run_pipeline

DATA_PATH = "data/sample_stock_2013_2023.csv"
BASELINE_SEED = 123
N_SEEDS = 20


def main():
    rng = np.random.default_rng(0)
    seeds = [BASELINE_SEED] + list(rng.choice(1_000_000, size=N_SEEDS - 1, replace=False))

    base_config = PipelineConfig()
    rows = []
    baseline_signals = None

    for seed in seeds:
        config = PipelineConfig(**{**base_config.__dict__, "prob_up_seed": int(seed)})
        result = run_pipeline(DATA_PATH, config)
        df = result.df
        n_trades = (df["Trade"] != "").sum()

        if seed == BASELINE_SEED:
            baseline_signals = df["Signal"].copy()
            diff = 0
        else:
            diff = (df["Signal"] != baseline_signals).sum()

        rows.append({
            "seed": int(seed),
            "total_return": result.perf["total_return"],
            "final_value": result.perf["final_value"],
            "max_drawdown": result.perf["max_drawdown"],
            "n_trades": n_trades,
            "signals_diff_from_baseline": diff,
        })
        print(f"seed={seed:>7}  total_return={rows[-1]['total_return']:>8.2%}  "
              f"trades={n_trades:>3}  signals_diff={diff:>4}")

    table = pd.DataFrame(rows)
    table.to_csv("outputs/seed_sweep.csv", index=False)

    print()
    print("=" * 70)
    print(f"Seed sweep summary (n={len(table)} seeds, baseline seed={BASELINE_SEED})")
    print("=" * 70)
    print(f"Total return : min={table['total_return'].min():.2%}  "
          f"max={table['total_return'].max():.2%}  "
          f"mean={table['total_return'].mean():.2%}  "
          f"std={table['total_return'].std():.2%}")
    print(f"Range (max - min) = {table['total_return'].max() - table['total_return'].min():.2%}")
    print(f"Trades       : min={table['n_trades'].min()}  max={table['n_trades'].max()}")
    print(f"Signals differing from baseline: mean={table['signals_diff_from_baseline'].mean():.1f} "
          f"out of ~2,470 scored rows ({table['signals_diff_from_baseline'].mean()/2470:.1%})")
    print()
    print("Saved full table -> outputs/seed_sweep.csv")


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    main()
