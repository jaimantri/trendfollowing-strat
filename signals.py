"""
Step 2 — THE SIGNAL (time-series / absolute momentum)
=====================================================

We turn raw prices into a per-asset "is this trending up?" score.

DESIGN CHOICES AND WHY
----------------------
1) MONTHLY decisions, not daily.
   Trend is a slow, months-long phenomenon. Reacting to daily wiggles just buys
   noise and racks up trading costs. So we look at month-end prices and hold for
   the month. (We still keep daily prices around to measure risk in Step 3.)

2) ENSEMBLE of lookbacks, not one magic number.
   A single lookback (say 12 months) invites the question "why not 11 or 13?".
   If the edge only works for one specific number, it's curve-fitting. We instead
   average several horizons (3, 6, 12 months). A real edge survives averaging.
   Output is a "trend score" in [0, 1] = fraction of lookbacks that are positive.

3) ABSOLUTE momentum (own return vs zero / vs cash), long-or-cash.
   We ask "is THIS asset trending up?" not "is it beating its peers?". If nothing
   trends up, the score is 0 everywhere and we'll sit in cash. That cash option is
   what protects capital in bear markets.
"""

import pandas as pd
from data import download_prices, UNIVERSE, CASH_PROXY

# Lookback horizons in TRADING days (~21 days per month).
# 3, 6, 12 months — a spread of short/medium/long trend. Averaging them is the
# anti-overfitting move.
LOOKBACKS = {"3m": 63, "6m": 126, "12m": 252}

# Skip-month ("12-1") knob: exclude the most recent N trading days from every
# lookback. This is STANDARD for cross-sectional single-STOCK momentum (last
# month mean-reverts on idiosyncratic noise). We TESTED it here and it HURT:
# Sharpe 0.72 -> 0.56 and skew -0.41 -> -0.65, getting worse the more we skip.
# Reason: for asset-class TIME-SERIES trend used as a regime filter, the recent
# month is trend-continuation info, and dropping it makes us slower to de-risk.
# So we default it OFF (0) but keep it tunable. (Evidence: skip sweep, 2026-06.)
SKIP_DAYS = 0


def month_end_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Collapse daily prices to the LAST trading day of each month.

    WHY: trend decisions are monthly (see design note 1). 'ME' = month-end.
    """
    return prices.resample("ME").last()


def trend_score_daily(prices: pd.DataFrame, lookbacks=None, skip=SKIP_DAYS) -> pd.DataFrame:
    """For each asset, each DAY, a trend score in [0, 1].

    score = fraction of the lookback horizons over which the asset's total
    return was positive. 1.0 = trending up on every horizon; 0.0 = trending up on
    none (a clean downtrend -> we'll hold cash instead).

    SKIP-MONTH ("12-1") CONVENTION: each lookback measures the return over
    [t - days, t - skip], i.e. we EXCLUDE the most recent `skip` (~21) days. The
    last month shows short-term REVERSAL (last month's pop tends to fade), which
    is the opposite of momentum and would pollute the signal. Standard in the
    academic momentum literature (Jegadeesh-Titman).

    `lookbacks` lets the validation suite perturb the horizons to test robustness.
    """
    lookbacks = lookbacks or LOOKBACKS
    assets = [c for c in prices.columns if c in UNIVERSE]  # exclude cash proxy
    px = prices[assets]

    # For each lookback, a boolean DataFrame: was the skip-adjusted return > 0?
    votes = []
    for days in lookbacks.values():
        trailing_return = px.shift(skip) / px.shift(days) - 1.0   # [t-days, t-skip]
        votes.append((trailing_return > 0).astype(float))

    # Average the votes across horizons -> trend score in [0,1].
    return sum(votes) / len(votes)


def trend_score(prices: pd.DataFrame) -> pd.DataFrame:
    """Month-end sample of the daily trend score (used for snapshot display)."""
    return month_end_prices(trend_score_daily(prices))


if __name__ == "__main__":
    prices = download_prices()
    scores = trend_score(prices)

    print("=== MOST RECENT TREND SCORES (1.0 = uptrend on all horizons) ===\n")
    latest = scores.iloc[-1].sort_values(ascending=False)
    for ticker, score in latest.items():
        bar = "#" * int(round(score * 3))  # 3 horizons -> 0..3 blocks
        state = "LONG " if score >= 0.5 else "cash "
        print(f"  {ticker:5s} score={score:.2f} [{bar:3s}] -> {state} {UNIVERSE[ticker]}")

    n_long = int((latest >= 0.5).sum())
    print(f"\nAs of {scores.index[-1].date()}: {n_long}/{len(latest)} assets in an uptrend.")
