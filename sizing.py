"""
Step 3 — RISK SIZING (inverse-vol weighting + volatility targeting)
===================================================================

The signal said WHAT to hold (trend score per asset). This module says HOW MUCH,
turning scores into actual portfolio weights that control risk.

THE TWO IDEAS
-------------
1) INVERSE-VOL WEIGHTING ("risk parity"):
   weight_i proportional to  score_i / volatility_i.
   Calm assets get bigger dollar weights, wild assets get smaller ones, so each
   contributes a SIMILAR amount of risk. Stops one volatile asset (EEM) from
   secretly dominating the whole portfolio's P&L.

2) VOLATILITY TARGETING:
   We estimate the portfolio's own volatility from the covariance matrix of recent
   returns, then scale total exposure toward a target (TARGET_VOL). Because
   volatility clusters in time, this de-risks BEFORE/through turbulent stretches
   and re-risks in calm ones — which lifts Sharpe and trims drawdowns.

PHASE-1 RULE: gross exposure is capped at 1.0 (100%). No leverage yet — we must
prove the unlevered edge first. Raising MAX_GROSS above 1.0 later == leverage.
"""

import numpy as np
import pandas as pd

VOL_WINDOW = 63          # ~3 months of daily returns to estimate risk
TARGET_VOL = 0.10        # 10% annualized portfolio vol target
MAX_GROSS = 1.0          # Phase 1: no leverage. Phase 2: raise this.
ANNUALIZE = np.sqrt(252) # daily vol -> annual vol


def asset_vols(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Trailing annualized volatility per asset (rolling std of daily returns).

    WHY trailing/rolling: risk is time-varying. A 3-month window adapts to the
    CURRENT regime instead of using one stale number for all of history.
    """
    return daily_returns.rolling(VOL_WINDOW).std() * ANNUALIZE


def target_weights_on(date, scores_row, daily_returns,
                      vol_window=VOL_WINDOW, target_vol=TARGET_VOL,
                      max_gross=MAX_GROSS) -> pd.Series:
    """Compute target weights for ONE rebalance date.

    Inputs are everything KNOWN as of `date` (we'll be careful in the backtest
    never to peek at the future). Returns a weight per asset; the leftover up to
    1.0 is implicitly held in cash. The vol_window/target_vol/max_gross args let
    the validation suite perturb the risk model to test robustness.
    """
    assets = scores_row.index

    # --- 1. inverse-vol * trend-score base weights ---
    window = daily_returns.loc[:date, assets].tail(vol_window)
    vols = window.std() * ANNUALIZE
    vols = vols.replace(0, np.nan)

    raw = (scores_row / vols).fillna(0.0)
    raw[scores_row < 0.5] = 0.0          # only hold assets actually trending up
    raw[raw < 0] = 0.0                   # long-only

    if raw.sum() == 0:
        return pd.Series(0.0, index=assets)  # nothing trending -> all cash

    w = raw / raw.sum()                  # normalize -> relative risk-parity weights

    # --- 2. scale the whole book toward the target volatility ---
    # Portfolio vol = sqrt(w' * Cov * w). Cov captures how assets move TOGETHER,
    # so diversification (low correlation) is rewarded automatically.
    cov = window.cov() * 252
    port_var = float(w.values @ cov.values @ w.values)
    port_vol = np.sqrt(max(port_var, 1e-12))

    scale = min(max_gross, target_vol / port_vol)  # capped at 1.0 in Phase 1
    return w * scale


if __name__ == "__main__":
    from data import download_prices, UNIVERSE
    from signals import trend_score

    prices = download_prices()
    assets = [c for c in prices.columns if c in UNIVERSE]
    daily_returns = prices[assets].pct_change()
    scores = trend_score(prices)

    date = scores.index[-1]
    w = target_weights_on(date, scores.iloc[-1], daily_returns)

    print(f"=== TARGET PORTFOLIO as of {date.date()} ===\n")
    for ticker, weight in w[w > 0].sort_values(ascending=False).items():
        print(f"  {ticker:5s} {weight*100:5.1f}%   {UNIVERSE[ticker]}")
    print(f"\n  CASH  {(1 - w.sum())*100:5.1f}%")
    print(f"\n  Gross invested: {w.sum()*100:.1f}%  (capped at {MAX_GROSS*100:.0f}% in Phase 1)")
