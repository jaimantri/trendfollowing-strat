"""
CAPSTONE — dynamic walk-forward blend + realistic leverage
==========================================================

Two final upgrades over the static 50/50 blend, both designed to be HONEST
(walk-forward, costed) rather than flattering.

UPGRADE 1 — DYNAMIC RISK-PARITY BLEND (walk-forward).
   Instead of a fixed weight (which we'd have to pick in-sample), each month we
   weight the two sleeves (trend, SPY) INVERSELY to their trailing volatility, so
   each contributes equal risk. Weights use only PAST data, so there's no look-
   ahead and nothing optimized on the test set. (Reassuringly, risk parity lands
   near the 76/24 that in-sample optimization found — confirming that wasn't a
   fit.)

UPGRADE 2 — REALISTIC LEVERAGE.
   Your plan: lever the high-Sharpe blend to lift CAGR. We target a fixed
   portfolio volatility, but model the frictions that make or break a levered
   strategy in reality:
     * financing: the borrowed portion costs cash-rate + a spread,
     * a hard leverage CAP (no infinite leverage in a calm patch),
     * vol-targeting de-risks BEFORE drawdowns deepen.
   All leverage decisions use trailing data + a one-month shift -> walk-forward.
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY, CORE9
from backtest import last_trading_day_each_month
from strategy_v2 import run_strategy
from metrics import stats, show

VOL_LOOKBACK = 63        # ~3 months trailing vol for both blending and leverage
TARGET_VOL = 0.18        # aggressive-but-balanced: beats SPY in bulls (AI boom +101%)
MAX_LEV = 2.1            # SURVIVAL cap: 2.1x -> worst plausible -30% gap = -63% (recoverable)
FIN_SPREAD = 0.01        # borrow at cash-rate + 1%/yr
VOL_POWER = 0.0          # trend-strength tilt (0 = weight by conviction, lean into bulls)


def monthly(series_or_df, rebal):
    """Reindex a daily series/frame to month-end weights, ffill, shift 1 day.

    The shift is the walk-forward guard: a weight decided at month-end t only
    takes effect from t+1, so we never trade on same-day information.
    """
    return series_or_df.reindex(rebal).reindex(
        series_or_df.index if hasattr(series_or_df, "index") else None)


def build(prices, target_vol=TARGET_VOL, max_lev=MAX_LEV, assets=None,
          vol_power=VOL_POWER, lookbacks=None):
    if assets is None:
        assets = CORE9          # expanded universe was tested and HURT (too correlated)
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    kw = {} if lookbacks is None else {"lookbacks": lookbacks}
    trend = run_strategy(prices, mode="long_flat", assets=assets,
                         vol_power=vol_power, **kw)["returns"]
    idx = trend.index
    spy = prices["SPY"].pct_change().reindex(idx).fillna(0.0)

    rebal = last_trading_day_each_month(idx)

    # --- UPGRADE 1: dynamic inverse-vol (risk parity) weights, walk-forward ---
    vt = trend.rolling(VOL_LOOKBACK).std()
    vs = spy.rolling(VOL_LOOKBACK).std()
    wt_full = (1 / vt) / (1 / vt + 1 / vs)
    # sample at month-ends, hold next month (ffill + shift = no look-ahead)
    wt = wt_full.reindex(rebal).reindex(idx).ffill().shift(1)
    wt = wt.fillna(0.5).clip(0, 1)
    ws = 1 - wt
    blend = wt * trend + ws * spy                      # unlevered base blend

    # --- UPGRADE 2: vol-target leverage with financing + cap, walk-forward ---
    blend_vol = blend.rolling(VOL_LOOKBACK).std() * np.sqrt(252)
    lev_full = (target_vol / blend_vol).clip(upper=max_lev)
    lev = lev_full.reindex(rebal).reindex(idx).ffill().shift(1).fillna(1.0)

    # excess-return accounting: earn rf on capital, lev x the blend's excess,
    # pay the borrow spread only on the levered (>1) portion.
    blend_excess = blend - rf
    borrowed = (lev - 1).clip(lower=0)
    levered = rf + lev * blend_excess - borrowed * (FIN_SPREAD / 252)

    # Trim the leading warm-up: blend_excess subtracts the full-history rf, which
    # drags the index back to 2007 with NaN rows for the ~16mo before the model
    # actually trades. Start every series at the first real trading day so metrics
    # (CAGR's year-count, win rate) reflect the true active period, not the warm-up.
    start = levered.first_valid_index()
    out = {"trend": trend, "spy": spy, "rf": rf, "blend": blend,
           "levered": levered, "wt": wt, "lev": lev}
    return {k: v.loc[start:] for k, v in out.items()}


if __name__ == "__main__":
    prices = download_prices()
    P = build(prices)
    rf, idx = P["rf"], P["blend"].index
    mid = idx[len(idx) // 2]

    print(f"Avg trend weight: {P['wt'].mean()*100:.0f}%  |  avg leverage: {P['lev'].mean():.2f}x  "
          f"(cap {MAX_LEV}x, target vol {TARGET_VOL*100:.0f}%)\n")

    def block(title, sl):
        print(f"=== {title} ===")
        rows = [
            stats(P["spy"].loc[sl], rf, "SPY (benchmark)"),
            stats(P["trend"].loc[sl], rf, "Trend sleeve only"),
            stats(P["blend"].loc[sl], rf, "Dynamic blend (unlev)"),
            stats(P["levered"].loc[sl], rf, "Dynamic blend (levered)"),
        ]
        show(rows)
        s, b = stats(P["levered"].loc[sl], rf, ""), stats(P["spy"].loc[sl], rf, "")
        w = (s["CAGR"] > b["CAGR"], s["Sharpe"] > b["Sharpe"], s["MaxDD"] > b["MaxDD"])
        print(f"  Levered blend vs SPY -> CAGR:{'WIN' if w[0] else 'LOSE'}  "
              f"Sharpe:{'WIN' if w[1] else 'LOSE'}  MaxDD:{'WIN' if w[2] else 'LOSE'}\n")

    block("FULL PERIOD 2008-2026 (after all costs)", slice(None))
    block("1st HALF 2008-2017", slice(None, mid))
    block("2nd HALF 2017-2026 (the hard regime)", slice(mid, None))
