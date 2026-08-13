import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configurable thresholds. Defaults follow the example values from the
# project spec; override via generate_signals()'s keyword arguments (main.py
# does this from its own Configuration block) rather than editing these.
# ---------------------------------------------------------------------------
BUY_PROBABILITY_THRESHOLD = 0.70
SELL_PROBABILITY_THRESHOLD = 0.30

BUY_SCORE_THRESHOLD = 2
SELL_SCORE_THRESHOLD = -2


def _score_row(prob_up, price, ma_short, ma_long, vwap,
                buy_prob_threshold, sell_prob_threshold):
    """
    Score one day's four conditions on a symmetric +1 / -1 / 0 scale each,
    for a total score in [-4, +4].

    Each condition is scored symmetrically rather than "+1 if bullish,
    else 0": a "+1 only" scheme can't distinguish "no strong opinion"
    (e.g. Prob_Up=50%) from "confidently bearish" (Prob_Up=10%) -- both
    would score 0. Scoring -1 for a genuinely bearish condition keeps
    that distinction and makes SELL evidence count as real evidence,
    not just an absence of BUY evidence.

    Returns (score, reasons) where reasons is a list of short strings
    used to build the human-readable explanation.
    """
    score = 0
    reasons = []

    if prob_up > buy_prob_threshold:
        score += 1
        reasons.append(f"Prob_Up={prob_up:.0%} > {buy_prob_threshold:.0%} (bullish)")
    elif prob_up < sell_prob_threshold:
        score -= 1
        reasons.append(f"Prob_Up={prob_up:.0%} < {sell_prob_threshold:.0%} (bearish)")
    else:
        reasons.append(f"Prob_Up={prob_up:.0%} (neutral)")

    if price > ma_short:
        score += 1
        reasons.append(f"Price {price:.2f} > MA_short {ma_short:.2f} (bullish)")
    elif price < ma_short:
        score -= 1
        reasons.append(f"Price {price:.2f} < MA_short {ma_short:.2f} (bearish)")
    else:
        reasons.append("Price == MA_short (neutral)")

    if ma_short > ma_long:
        score += 1
        reasons.append(f"MA_short {ma_short:.2f} > MA_long {ma_long:.2f} (bullish trend)")
    elif ma_short < ma_long:
        score -= 1
        reasons.append(f"MA_short {ma_short:.2f} < MA_long {ma_long:.2f} (bearish trend)")
    else:
        reasons.append("MA_short == MA_long (neutral)")

    if price > vwap:
        score += 1
        reasons.append(f"Price {price:.2f} > VWAP {vwap:.2f} (bullish)")
    elif price < vwap:
        score -= 1
        reasons.append(f"Price {price:.2f} < VWAP {vwap:.2f} (bearish)")
    else:
        reasons.append("Price == VWAP (neutral)")

    return score, reasons


def generate_signals(df, price_col="Adj Close", prob_col="Prob_Up",
                      ma_short_col="MA20", ma_long_col="MA50", vwap_col="VWAP",
                      buy_prob_threshold=BUY_PROBABILITY_THRESHOLD,
                      sell_prob_threshold=SELL_PROBABILITY_THRESHOLD,
                      buy_score_threshold=BUY_SCORE_THRESHOLD,
                      sell_score_threshold=SELL_SCORE_THRESHOLD):
    """
    Generate a BUY / SELL / HOLD signal for every row, using only that
    row's own values -- Prob_Up_t, MA_t, VWAP_t and price_t are all
    trailing windows ending at t (see indicators.py / random_walk.py), so
    no row ever reads information from after day t.

    IMPORTANT: this decides what the strategy believes at the CLOSE of
    day t. It does not decide when a trade executes. Since the signal is
    only knowable after t's close, the Phase 7 backtest must execute on
    day t+1, not day t -- that assumption lives in portfolio.py, not here.

    Combines three inputs (Section 11 of the spec):
      A. Monte Carlo probability  (Prob_Up vs buy/sell probability thresholds)
      B. Moving Average trend     (Price vs MA_short, MA_short vs MA_long)
      C. VWAP condition           (Price vs VWAP)
    into one score in [-4, +4], then maps the score to BUY/SELL/HOLD via
    configurable score thresholds.

    Adds three columns to df:
      Score  : int in [-4, 4], or NaN during warm-up
      Signal : "BUY" / "SELL" / "HOLD"
      Reason : human-readable explanation of the score

    Rows missing any required input (indicator warm-up) get Score=NaN,
    Signal="HOLD" (no confirmed opinion -> do nothing), and a Reason
    saying so.
    """
    scores = []
    signals = []
    reasons = []

    for _, row in df.iterrows():
        inputs = [row[prob_col], row[price_col], row[ma_short_col],
                  row[ma_long_col], row[vwap_col]]

        if any(pd.isna(x) for x in inputs):
            scores.append(np.nan)
            signals.append("HOLD")
            reasons.append("insufficient data (indicator warm-up)")
            continue

        score, row_reasons = _score_row(
            row[prob_col], row[price_col], row[ma_short_col],
            row[ma_long_col], row[vwap_col],
            buy_prob_threshold, sell_prob_threshold,
        )

        if score >= buy_score_threshold:
            signal = "BUY"
        elif score <= sell_score_threshold:
            signal = "SELL"
        else:
            signal = "HOLD"

        scores.append(score)
        signals.append(signal)
        reasons.append(f"Score={score:+d} -> {signal} | " + "; ".join(row_reasons))

    df["Score"] = scores
    df["Signal"] = signals
    df["Reason"] = reasons
    return df
