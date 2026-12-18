# Project Defense — Enhanced Random Walk Trading Strategy

Prep notes for the mock-interview pass (Why? Why not? What happens if?
Prove it. Where can this fail?). Draft answers below are grounded in what
was actually built and actually observed in this repo — rewrite them in
your own words before using them out loud; the value is in being able to
defend the reasoning unscripted, not in reciting this file.

## Why did I choose this problem?

The Random Walk Hypothesis is usually taught as a binary: either markets
are efficient and technical/statistical signals are noise, or they aren't
and some model can predict them. I wanted a project that rejects that
binary — treat the random walk as a genuine probabilistic *baseline*
(Monte Carlo on the stock's own empirical return distribution), and ask
whether cheap, classical, interpretable filters (trend, price-vs-volume
context) can usefully condition that baseline into a decision, rather
than either trusting it blindly or throwing it out. It's also a project
that forces the full stack of a real quant workflow — data integrity,
no-look-ahead backtesting, risk metrics, benchmarking — in a scope small
enough to actually finish and audit end to end.

## Why is this problem financially useful?

Two separate answers. First, directly: a system whose output is a
probability plus a plain-English reason, not a black-box label, is
something a discretionary trader or a risk desk can actually incorporate
into a decision — even a strategy that doesn't beat buy-and-hold on raw
return can still be useful if it demonstrably reduces drawdown (which this
one does — see [What failed?](#what-failed)). Second, indirectly: this
project builds reusable infrastructure — rolling parameter estimation, a
leakage-safe backtest engine, a metrics module that works on any portfolio
value series, a Buy & Hold benchmark — that every harder project after
this one (regime detection, cross-sectional alpha, portfolio optimization)
depends on. Getting this layer right once means not re-deriving it five
more times.

## What is the mathematical intuition?

Log returns are additive, so compounding is exponentiation of a sum:

```
P_t = P_(t-1) * exp(r_t),   r_t ~ N(mu_t, sigma_t)
```

`mu_t` and `sigma_t` are estimated from a rolling 20-day window rather
than the full-sample mean/std, so the model tracks the current regime
instead of a stale global average. This deliberately does **not** apply
the GBM Itô drift correction (`-sigma^2/2`) — that correction converts an
*arithmetic*-return drift into a log-price drift, and `mu_t` here is
already the empirical mean of the log returns themselves, so applying the
correction would double-count it. Monte Carlo turns that distribution into
an empirical distribution of terminal prices at a chosen horizon; `Prob_Up`
is just the fraction of simulated paths finishing above today's price —
a non-parametric readout that stays correct even if the underlying draw
distribution changes later (e.g. to bootstrapped historical returns).

MA and VWAP add two roughly-independent pieces of structure: MA is a
trend/momentum proxy, VWAP is a price-relative-to-recent-trading-activity
proxy. The score is a simple, transparent ensemble — combining a few
weak, partially independent signals to reduce the variance of trusting any
one of them alone.

## What are my assumptions?

- Returns are adequately modeled as i.i.d. Normal within each 20-day
  window (no fat tails, no skew, no autocorrelation in the shock itself).
- No leverage, no shorting, no transaction costs by default (costs are a
  config toggle, never actually turned on and tested).
- Full capital in on every BUY, full liquidation on every SELL — no
  risk-based or volatility-based position sizing.
- Any order fills completely at the quoted execution price — no
  liquidity/market-impact constraint. **Shown to fail** at extreme
  historical scale (see below).
- Next-day execution at the open, since a signal built from day *t*'s own
  close can't be acted on until *t*'s close has actually happened.
- Adjusted OHLC is trustworthy where the source provides it; two external
  spreadsheets were explicitly rejected during this project rather than
  trusted (mislabeled columns; a broken auto-fill sequence standing in for
  a real Close price).
- VWAP is a 20-day rolling Typical-Price-weighted average — an explicit
  approximation, not true intraday VWAP, which daily bars can't
  reconstruct.
- Single stock at a time; no cross-sectional or portfolio-level assumption.

## What are the alternative approaches?

- **Pure technical rules** (MA crossover, RSI, MACD alone) — simpler, but
  no probabilistic core and no honest uncertainty quantification.
- **Econometric forecasting** (ARIMA for mean, GARCH for volatility) —
  would model volatility clustering far more rigorously than a flat
  rolling standard deviation.
- **ML classifiers** (logistic regression, gradient boosting on engineered
  features) — could capture nonlinear feature interactions the additive
  score can't, at real cost to interpretability and real overfitting risk
  on a single-stock, few-thousand-row dataset.
- **Full stochastic-volatility / jump-diffusion models** (Heston,
  Merton) — more sophisticated continuous-time math, likely overkill and
  harder to explain for a discrete daily strategy.
- **Bootstrapped historical returns** instead of parametric Normal draws
  — would capture the real empirical skew/fat tails without assuming
  normality; a natural next iteration of the same engine.
- **Reinforcement learning** on the trading decision itself — end-to-end
  optimized, but a black box and very data-hungry relative to one stock's
  history.

I chose the interpretable middle path deliberately, not by default.

## Why did I choose this model?

Interpretability was a hard constraint, not a nice-to-have: every number
in the final decision traces back to a named, explainable statistic, and
every trade has a printed `Reason` string. It's still quantitatively
grounded — real Monte Carlo, real log-return math, not just rule-of-thumb
technical analysis — but a hand-specified, symmetric, config-driven score
has far fewer effective degrees of freedom than a trained classifier
would, which matters a lot when the entire dataset is one stock's price
history.

## How did I prevent data leakage?

- Every indicator (MA, rolling mu/sigma, VWAP) is a trailing window ending
  at day *t* — never reads *t+1* or later.
- The historical Monte Carlo loop (`compute_historical_prob_up`) is seeded
  only with `mu_t`, `sigma_t`, `price_t` for each row — verified by
  construction, not just by comment.
- The single most important guard: a signal decided at day *t*'s close is
  executed at day *t+1*'s open, never at day *t*'s own close — enforced
  structurally in `portfolio.run_backtest` via a "pending signal executed
  on the next iteration" pattern, not just documented.
- A real leakage-adjacent bug was caught and fixed mid-project: the
  one-off Monte Carlo demo used a fixed integer seed; reused unchanged
  across ~2,470 historical days, that would have replayed an *identical*
  random draw pattern every day, just rescaled by that day's mu/sigma —
  not genuine independent sampling. Fixed by threading one persistent
  `np.random.Generator` through the whole historical loop.
- Each day's price adjustment factor uses only that day's own Close/Adj
  Close ratio — no future ratios borrowed.
- No train/test split exists because there's no fitted model to overfit —
  thresholds are fixed constants from the spec, not learned. That's also
  a limitation (see [What would I do differently](#what-would-i-do-differently-with-another-month)).

## How did I evaluate it?

Full chronological backtest with cash, shares, and portfolio value tracked
at every day. Standard metrics: total return, net profit, daily and
cumulative returns, running peak, drawdown, max drawdown — computed by the
same `summarize_performance` function for both the strategy and the Buy &
Hold benchmark, so the comparison is apples-to-apples rather than two
independently-coded calculations that could silently diverge.

Every phase was sanity-checked before moving to the next, not just the
final number — e.g. verifying `sign(Rolling_Mean)` agreed with
`Prob_Up > 50%` on 97.3% of rows, visually inspecting every generated
chart for a phase before building on top of it.

Most importantly: the entire, unmodified pipeline was re-run against a
second, independent stock (Adani Enterprises, fetched live from Yahoo
Finance) specifically to stress-test generality. That single test caught
two real issues a one-stock evaluation would never have surfaced — a
VWAP/Adj-Close basis mismatch, and the no-liquidity assumption breaking
outright at extreme historical price/volume scale.

## What failed?

- The strategy **underperformed Buy & Hold on raw return on both tested
  stocks**, during periods of strong sustained uptrend: 28.70% vs. 142.44%
  on the first stock; 5,068.77% vs. 6,799.96% on the second (10-year
  window). Time spent flat in cash between trades cost more in missed
  compounding than the MA/VWAP/Monte Carlo filtering saved.
- It **did** cut max drawdown meaningfully on both: -18.06% vs. -24.51%;
  -47.74% vs. -71.35%. So it failed at "beat the market" and partially
  succeeded at "reduce risk" — a genuinely mixed result, not spun either
  direction.
- The no-liquidity assumption failed outright when tested at extreme
  scale: run on 24 years of the second stock's history (prices from
  ₹0.05 to ₹3,000+), the backtest tried to buy several multiples of a
  day's actual trading volume in a single order, producing an economically
  meaningless ₹8.76 billion result from ₹100,000 starting capital.
- Two external data sources turned out to be actively corrupted (columns
  mislabeled/swapped in one spreadsheet; a broken Excel auto-fill sequence
  standing in for a real Close price in another) and had to be rejected
  rather than used — a real data-quality failure, not a strategy failure,
  but a genuine part of the project's story and a reminder that "the data
  says X" always needs independent verification.
- No formal statistical significance testing was done on the
  outperformance/underperformance gap. With two single-stock backtests, I
  cannot claim with any confidence whether the strategy has real edge, or
  whether both results are just sampling noise from two histories that
  both happened to be dominated by strong uptrends.

## What would I do differently with another month?

- Test across many more stocks **and, critically, across different market
  regimes** — a real sustained bear market, a genuinely sideways/choppy
  market — since both current test datasets were uptrend-dominated. As is,
  the results can't separate "the strategy adds no value" from "the
  strategy adds value specifically when markets chop, and neither test
  period had enough chop to show it."
- Add proper walk-forward validation for the signal thresholds. They were
  never p-hacked after the fact, but they were also never rigorously
  chosen — they're the example values from the original spec.
- Add volatility-based or fixed-fractional position sizing, plus a
  volume-based cap on order size, instead of the current all-in/all-out
  rule with no liquidity constraint.
- Actually turn on and evaluate the transaction-cost toggle (wired in but
  never tested) — with 65-136 trades depending on the dataset, realistic
  costs could plausibly erase a meaningful chunk of any edge.
- Add proper risk-adjusted metrics (Sharpe, Sortino, CAGR) — comparing
  raw total return and max drawdown side by side isn't a full comparison
  against Buy & Hold.
- Try bootstrapped historical returns instead of parametric Normal draws
  in the Monte Carlo step, and check whether `Prob_Up` changes materially
  during known fat-tail events (e.g. the 2023 Hindenburg-report crash
  window in the second stock's history).
- Build the paper-trading automation scaffold (data fetch → persisted
  state → simulated order execution, no real money) to see whether
  whatever edge exists survives the move from a static CSV replay to a
  live, incrementally-updating feed.
