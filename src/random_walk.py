import numpy as np
import pandas as pd


def simulate_monte_carlo_paths(start_price, mu, sigma, horizon,
                                n_simulations, rng=None):
    """
    Simulate `n_simulations` future price paths over `horizon` trading days.

    Formulation
    -----------
    We already work in log-return space (Return = ln(P_t / P_{t-1})), and
    mu/sigma are estimated directly from that log-return series (see
    indicators.calculate_rolling_mean / calculate_rolling_volatility). So
    the mathematically consistent way to compound simulated returns is:

        P_{t+1} = P_t * exp(r_t),   r_t ~ N(mu, sigma)

    rather than the arithmetic P_t = P_{t-1} * (1 + k_t), which assumes
    k_t is a SIMPLE return -- feeding a log-return mu/sigma into that
    formula silently mixes two different return conventions, and can
    even let price go negative.

    This does NOT apply the usual GBM "-sigma^2/2" drift correction.
    That correction converts an arithmetic-return drift into a
    log-price drift; it's irrelevant here because mu is already the
    empirical mean of the log returns themselves -- there is no
    arithmetic-to-log conversion happening, so applying the correction
    would double count it. Each day's log return is drawn independently
    (the random walk assumption: future changes don't depend on past
    ones) and cumulatively summed, since sums of log returns compound
    correctly under exp().

    Parameters
    ----------
    start_price : float
        Price the simulation starts from.
    mu : float
        Estimated mean daily log return (drift).
    sigma : float
        Estimated daily log-return volatility.
    horizon : int
        Number of future trading days to simulate.
    n_simulations : int
        Number of independent simulated paths.
    rng : None, int, or np.random.Generator
        - None -> a fresh, non-deterministic Generator is created.
        - int -> a fresh Generator seeded with that value (reproducible
          for a single call, e.g. a one-off demo).
        - an existing np.random.Generator -> used as-is, so its state
          advances across repeated calls. Pass the SAME Generator
          instance across many calls (e.g. one call per historical day)
          so each call draws genuinely fresh randomness instead of
          replaying an identical draw pattern every time -- reusing a
          fixed integer seed on every call would make every day's
          random draws identical (just rescaled by that day's mu/sigma),
          which is not real Monte Carlo sampling across days.

    Returns
    -------
    np.ndarray, shape (n_simulations, horizon + 1)
        Column 0 is start_price for every path; columns 1..horizon are
        the simulated path.
    """
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    daily_log_returns = rng.normal(loc=mu, scale=sigma, size=(n_simulations, horizon))
    cumulative_log_returns = np.cumsum(daily_log_returns, axis=1)

    paths = np.empty((n_simulations, horizon + 1))
    paths[:, 0] = start_price
    paths[:, 1:] = start_price * np.exp(cumulative_log_returns)
    return paths


def summarize_simulation(paths, start_price):
    """
    Summarize a Monte Carlo simulation's terminal-day outcomes.

    Parameters
    ----------
    paths : np.ndarray, shape (n_simulations, horizon + 1)
        Output of simulate_monte_carlo_paths.
    start_price : float
        Price the simulation started from -- the threshold for the
        prob_up / prob_down split.

    Returns
    -------
    dict
        mean/median/quantiles of the final simulated price, plus the
        probability of finishing above/below start_price.
    """
    final_prices = paths[:, -1]

    return {
        "start_price": start_price,
        "mean_final_price": final_prices.mean(),
        "median_final_price": np.median(final_prices),
        "q05_final_price": np.quantile(final_prices, 0.05),
        "q25_final_price": np.quantile(final_prices, 0.25),
        "q75_final_price": np.quantile(final_prices, 0.75),
        "q95_final_price": np.quantile(final_prices, 0.95),
        "prob_up": float((final_prices > start_price).mean()),
        "prob_down": float((final_prices < start_price).mean()),
    }


def compute_historical_prob_up(df, price_col="Adj Close",
                                mu_col="Rolling_Mean",
                                sigma_col="Rolling_Volatility",
                                horizon=5, n_simulations=1000, seed=None):
    """
    For every historical row t, estimate P(price after `horizon` days > price_t)
    using ONLY information available at t: price_t itself, and mu_t/sigma_t
    (trailing rolling windows ending at t -- see indicators.py). No row ever
    reads a future price or a future return to compute its own probability.

    This is the Phase 5 step: it turns the one-off Monte Carlo demo from
    Phase 4 into a full time series, so every historical day gets a
    Prob_Up value that the Phase 6 signal engine can use. It is NOT the
    backtest itself -- it does not decide trades or touch the portfolio.

    Rows still inside the indicator warm-up period (mu_t, sigma_t, or
    price_t is NaN) get NaN rather than a fabricated probability.

    One np.random.Generator is created ONCE (seeded by `seed` for
    run-to-run reproducibility) and reused across all rows, so each day
    draws fresh random numbers instead of replaying the same pattern.

    Returns
    -------
    pd.Series aligned with df.index, name="Prob_Up".
    """
    rng = np.random.default_rng(seed)

    prices = df[price_col].to_numpy()
    mus = df[mu_col].to_numpy()
    sigmas = df[sigma_col].to_numpy()

    prob_up = np.full(len(df), np.nan)

    for t in range(len(df)):
        price_t, mu_t, sigma_t = prices[t], mus[t], sigmas[t]
        if np.isnan(price_t) or np.isnan(mu_t) or np.isnan(sigma_t):
            continue

        paths = simulate_monte_carlo_paths(
            start_price=price_t,
            mu=mu_t,
            sigma=sigma_t,
            horizon=horizon,
            n_simulations=n_simulations,
            rng=rng,
        )
        final_prices = paths[:, -1]
        prob_up[t] = (final_prices > price_t).mean()

    return pd.Series(prob_up, index=df.index, name="Prob_Up")
