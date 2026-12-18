# Enhanced Random Walk Trading Strategy

A quantitative trading system for a single stock at a time, built around the
idea that a pure Random Walk model is a weak *decision-maker* but a good
*probabilistic baseline* — Monte Carlo simulation on the stock's own
historical return distribution provides that baseline, and a Moving Average
trend filter plus a VWAP price/volume filter confirm or reject what it says
before any trade is generated.

The strategy is deliberately simple and transparent (a scored combination of
three signals, not a black box), and the whole point of the backtest is to
find out honestly whether that combination adds value over just buying and
holding — not to tune thresholds until it looks good.

## Core idea

```
P_t = P_(t-1) * exp(r_t),   r_t ~ N(mu_t, sigma_t)
```

Instead of one fixed `mu`/`sigma` for the whole dataset, both are estimated
from a rolling 20-day window, so the model adapts to current volatility
instead of assuming market conditions never change. For every historical
day, a Monte Carlo simulation (1,000 paths, 5-day horizon by default) turns
that into `Prob_Up` — the probability the price finishes higher than today.

`Prob_Up` is then combined with two trend/context filters:

- **Moving averages** — `Price > MA20`, `MA20 > MA50` (short-term and
  broader trend)
- **VWAP** — `Price > VWAP` (a rolling Typical-Price-weighted average,
  documented as an approximation since true intraday VWAP can't be
  reconstructed from daily bars)

into a single score in `[-4, +4]` (see [Signal scoring](#signal-scoring)),
which maps to a `BUY` / `SELL` / `HOLD` decision with a human-readable
`Reason` string explaining exactly why.

## What it produces

1. **A BUY/SELL/HOLD signal for every historical day**, each with a
   plain-English reason (`src/signals.py`).
2. **An intuitive chart** — price, both moving averages, VWAP, and the
   trades the backtest actually executed (`plots/strategy_overview.png`).
3. **A full portfolio backtest** — cash, shares, portfolio value, daily and
   cumulative return, drawdown, and max drawdown, tracked at every point in
   time, benchmarked against simple Buy & Hold (`src/portfolio.py`,
   `src/metrics.py`).

## Example output

![Strategy overview: price, moving averages, VWAP, and executed trades](plots/strategy_overview.png)

![Strategy vs Buy & Hold portfolio value](plots/portfolio_vs_benchmark.png)

On the included 10-year sample dataset (~2,500 trading days), the strategy
returned **28.70%** total return with a **-18.06%** max drawdown, versus
Buy & Hold's **142.44%** return and **-24.51%** max drawdown. The strategy
underperformed on raw return but held up better in drawdowns — reported here
exactly as computed, not adjusted to look better. See
[Assumptions & limitations](#assumptions--limitations) for why this
particular result shouldn't be read as "the strategy doesn't work" in
general.

## Project structure

```
Enhanced Random Walk/
├── data/                    # OHLCV CSVs, one file per stock
├── plots/                   # generated charts (see below)
├── outputs/                 # reserved for future non-plot outputs
├── src/
│   ├── data_loader.py       # CSV loading + dividend/split-adjusted OHLC
│   ├── indicators.py        # log returns, MA20/MA50, rolling mu/sigma, VWAP
│   ├── random_walk.py       # Monte Carlo engine + historical Prob_Up
│   ├── signals.py           # BUY/SELL/HOLD scoring engine
│   ├── portfolio.py         # backtest execution + Buy & Hold benchmark
│   ├── metrics.py           # returns, cumulative return, drawdown
│   └── visualization.py     # the three deliverable charts
├── main.py                  # orchestrates all phases end to end (CLI)
└── app.py                   # interactive Streamlit UI (same modules, no CLI editing)
```

Every module works on **any** CSV with the schema below — no ticker is ever
hardcoded. Point `DATA_PATH` at a different file and the whole pipeline runs
unchanged.

## Setup

```bash
pip install -r requirements.txt
```

## Data format

One CSV per stock, in `data/`, with columns:

```
Date, Open, High, Low, Close, Adj Close, Volume
```

`Adj Close` should be dividend/split back-adjusted. `data_loader.adjust_ohlc`
scales `Open`/`High`/`Low` by the same daily factor so every indicator built
from them (VWAP, next-day execution price) stays on the same adjusted basis
as `Adj Close` — without this, VWAP can drift by double-digit price units
purely from unadjusted vs. adjusted mismatch, especially over a multi-year
history.

## How to run

```bash
python main.py
```

This runs all phases in order — load data, compute indicators, run the
Monte Carlo demo, score every historical day, generate signals, backtest,
compute metrics, render charts, and compare against Buy & Hold — printing
progress and verification stats for each phase, and saving all charts to
`plots/`.

## Interactive UI

```bash
streamlit run app.py
```

Opens a browser UI for anyone reviewing this project without needing to
edit code:

- **Upload any stock's OHLCV CSV** (or leave it blank to use the bundled
  sample dataset) and re-run the entire pipeline against it.
- **Every config value** from the table below is a sidebar control —
  rolling window, MA periods, Monte Carlo horizon/simulation count, signal
  thresholds, initial capital, transaction cost.
- **Results in tabs**: strategy overview chart, the Monte Carlo
  probability series, signal counts with example reasons, the executed
  trade log, and the Buy & Hold comparison — plus a "Raw data" tab with a
  full download of the resulting dataset (every indicator, signal, and
  backtest column) so results can be independently verified in a
  spreadsheet, not just trusted on faith.
- **Bad input is rejected with a clear message, not a stack trace or a
  silent guess** — missing required columns, an unparseable date format,
  or a file too short to warm up the moving averages all show a specific
  error explaining what's wrong and how to fix it.

`app.py` is a thin orchestration layer — it calls the exact same `src/`
functions as `main.py`, in the same order, with no duplicated logic. A run
through the UI with default settings on the bundled dataset produces the
same numbers as `python main.py` (Final Value 128,699.73 vs. 242,443.16,
28.70% vs. 142.44% total return) — verified when this UI was built.

## Configuration

All in the config block at the top of `main.py`:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_PATH` | `data/sample_stock_2013_2023.csv` | which stock's CSV to load |
| `PRICE_COLUMN` | `Adj Close` | price basis for returns + moving averages |
| `ROLLING_WINDOW` | `20` | window for rolling mu, sigma, VWAP |
| `MA_SHORT` / `MA_LONG` | `20` / `50` | moving average periods |
| `FORECAST_HORIZON` | `5` | trading days the Monte Carlo simulates ahead |
| `N_SIMULATIONS` | `1000` | paths per Monte Carlo run |
| `BUY_PROBABILITY_THRESHOLD` | `0.70` | `Prob_Up` above this scores bullish |
| `SELL_PROBABILITY_THRESHOLD` | `0.30` | `Prob_Up` below this scores bearish |
| `BUY_SCORE_THRESHOLD` | `2` | total score at/above this → BUY |
| `SELL_SCORE_THRESHOLD` | `-2` | total score at/below this → SELL |
| `INITIAL_CAPITAL` | `100,000` | starting backtest capital |
| `EXECUTION_PRICE_COLUMN` | `Adj Open` | next-day execution price |
| `TRANSACTION_COST_PCT` | `0.0` | per-trade cost, off by default |

## Signal scoring

Four conditions, each scored **+1 / -1 / 0** (not just "+1 if bullish, else
0" — that scheme can't tell "no opinion" apart from "confidently bearish"):

| Condition | +1 (bullish) | -1 (bearish) |
|---|---|---|
| Monte Carlo | `Prob_Up > BUY_PROBABILITY_THRESHOLD` | `Prob_Up < SELL_PROBABILITY_THRESHOLD` |
| Short-term trend | `Price > MA_short` | `Price < MA_short` |
| Broader trend | `MA_short > MA_long` | `MA_short < MA_long` |
| Price/volume context | `Price > VWAP` | `Price < VWAP` |

Total score in `[-4, +4]` maps to `BUY` / `SELL` / `HOLD` via
`BUY_SCORE_THRESHOLD` / `SELL_SCORE_THRESHOLD`.

## No look-ahead bias

A signal at day *t* only ever uses information available at or before *t*'s
close — rolling `mu`/`sigma`, moving averages, and VWAP are all trailing
windows ending at *t*. Because the signal itself is only knowable *after*
day *t*'s close, the backtest executes trades at day *t+1*'s open, not
day *t*'s own close — see `portfolio.run_backtest` for the full reasoning.

## Assumptions & limitations

- No leverage, no short selling, no transaction costs by default (the last
  one is a config toggle, not a hardcoded assumption).
- No liquidity/market-impact modeling — position sizing assumes any order
  can be filled at the execution price. This is fine at normal share prices
  and volumes, but breaks down at extreme scale (validated by testing
  against a 24-year, sub-rupee-to-thousands-of-rupees dataset, where the
  backtest tried to buy several times a day's entire real trading volume —
  see git history / project notes for that test).
- Buy & Hold enters on day 0 of the *whole* dataset, not the day the
  strategy's indicators finish warming up — deliberately, since that
  asymmetry (Buy & Hold is fully invested from day 1; the strategy sits in
  cash while warming up) is a real cost of running the strategy, not
  something to normalize away.
- One stock's backtest result is one data point. The included sample
  underperformed Buy & Hold on raw return during a strong, sustained
  uptrend — expected for any strategy that spends time out of the market —
  while cutting max drawdown noticeably. Different market regimes (more
  chop, a real bear market) could tell a different story. No thresholds
  were tuned after the fact to make results look better.

## Roadmap

The next planned step is turning this into a scheduled, automated system —
fetch new data daily, persist portfolio state in a database, execute
signals through a broker API, starting in paper-trading (dry-run) mode
before any real capital is involved. Not yet implemented.
