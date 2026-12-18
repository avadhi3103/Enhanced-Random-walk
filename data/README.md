# Sample dataset

| field | value |
|---|---|
| file | `sample_ohlcv.csv` |
| ticker | **unknown** |
| exchange | **unknown** |
| source | **unknown** |
| downloaded | **unknown** |
| rows | 2,519 (2013-04-22 to 2023-04-21) |
| checked against | SBIN.NS and ICICIBANK.NS daily history from Yahoo Finance (checked 2026-12-18): **no match**. On 2013-04-22 this file opens at 41.07; SBIN.NS opened near ₹231 and ICICIBANK.NS near ₹205 (split-adjusted), and neither stock's raw price was anywhere near 41 either. So the file is not either of those two stocks. |
| adjustment | `Adj Close` is dividend/split back-adjusted by whatever provider originally produced this file. Open/High/Low are re-based to the same daily factor by `src/data_loader.adjust_ohlc`. **Volume is NOT split-adjusted** — a stock split would show as a jump in raw share volume with no real change in dollar trading activity, and nothing in this pipeline corrects for that. |
| why this name | This file was handed into the project already extracted from a two-stock (SBIN/ICICIBANK) toy dataset, before this project tracked data provenance at all. By the time that gap was noticed, neither the original ticker nor the source was recorded anywhere, and nobody working on the project could recall it. Renamed from `stocks_test.csv.csv` to `sample_ohlcv.csv` to drop the double extension and stop implying a false identity — this is honest about being an untraced sample, not a named, verifiable security. |

## What this means for every number in this repo

Every backtest result reported in `README.md` and `PROJECT_DEFENSE.md`
for this file is **not independently re-verifiable against a
public price history**, because there's no ticker to look one up with. The
numbers are internally reproducible (same code + same file always gives the
same output — see `PipelineConfig.prob_up_seed` for the one source of
run-to-run randomness), but nobody, including anyone on this project six
months from now, can check "does this actually match what SBIN or whatever
this really was did over 2013-2023." Treat every result on this dataset as
a demonstration of the *methodology*, not a validated claim about a real,
identifiable stock.

## Other data files in this folder

- `ADANIENT.csv`, `ADANIENT_recent10y.csv` — real, sourced data (Adani
  Enterprises, NSE, fetched live from Yahoo Finance's chart API). Kept
  local and gitignored — these were a one-off generality test, not
  part of the core project's published results.
