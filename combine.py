"""
THE REAL EDGE — combining trend with SPY (diversification + leverage)
=====================================================================

Standalone, our trend sleeve can't out-Sharpe SPY in a bull decade. But it's
LOW/NEGATIVELY correlated to SPY, and combining uncorrelated streams raises the
Sharpe above EITHER one alone (the only real free lunch in finance). Then we use
your leverage plan on the high-Sharpe blend to lift CAGR.

This module:
  1) measures the trend sleeve's correlation to SPY (why it diversifies),
  2) sweeps SPY/trend blends to find the highest-Sharpe mix,
  3) levers that blend to SPY's volatility and checks: does it beat SPY on all
     three of CAGR, Sharpe, AND maxDD?
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from metrics import stats, show, cagr, ann_vol, sharpe, max_drawdown
from backtest import run_backtest
from strategy_v2 import run_strategy


def best_blend(trend, spy, rf):
    """Scan static SPY/trend weights; return the max-Sharpe blend."""
    best = None
    for w in np.linspace(0, 1, 51):              # w = weight on TREND
        combo = w * trend + (1 - w) * spy
        sh = sharpe(combo, rf)
        if best is None or sh > best[1]:
            best = (w, sh, combo)
    return best


if __name__ == "__main__":
    prices = download_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)

    # Use Path A as the return engine (best standalone Sharpe).
    trend = run_strategy(prices, mode="long_flat")["returns"]
    idx = trend.index
    spy = prices["SPY"].pct_change().reindex(idx).fillna(0.0)

    corr = np.corrcoef(trend.values, spy.values)[0, 1]
    print(f"Correlation of trend sleeve to SPY: {corr:+.2f}")
    print("(low/negative -> strong diversifier)\n")

    w, sh, combo = best_blend(trend, spy, rf)
    print(f"Highest-Sharpe static blend: {w*100:.0f}% trend / {(1-w)*100:.0f}% SPY\n")

    rows = [
        stats(spy, rf, "SPY (benchmark)"),
        stats(trend, rf, "Trend only"),
        stats(combo, rf, f"Blend {w*100:.0f}/{(1-w)*100:.0f}"),
    ]

    # Lever the blend to SPY's volatility (your CAGR plan). Borrow at cash+1%.
    L = ann_vol(spy) / ann_vol(combo)
    borrow = (rf + 0.01 / 252)
    levered = combo * L - (L - 1) * borrow       # cost of the borrowed portion
    rows.append(stats(levered, rf, f"Blend x{L:.1f} (=SPY vol)"))

    print("=== BEATING SPY ON ALL THREE? (2008-2026, after costs) ===\n")
    show(rows)

    s = stats(levered, rf, "")
    b = stats(spy, rf, "")
    wins = (s["CAGR"] > b["CAGR"], s["Sharpe"] > b["Sharpe"], s["MaxDD"] > b["MaxDD"])
    print(f"\nLevered blend vs SPY -> CAGR:{'WIN' if wins[0] else 'lose'} "
          f"Sharpe:{'WIN' if wins[1] else 'lose'} MaxDD:{'WIN' if wins[2] else 'lose'}")

    # --- ROBUSTNESS: is the win real, or just the in-sample 76% weight + period? ---
    print("\n=== ROBUSTNESS OF THE BLEND ===")
    fixed = 0.5 * trend + 0.5 * spy            # un-optimized, chosen a priori
    print("\nFixed 50/50 blend (NO optimization):")
    show([stats(spy, rf, "SPY"), stats(fixed, rf, "50/50 blend")])

    mid = idx[len(idx) // 2]
    print("\n2nd half 2017-2026 (the hard regime) at the SAME 50/50 weight:")
    show([
        stats(spy.loc[mid:], rf, "SPY [2nd half]"),
        stats(fixed.loc[mid:], rf, "50/50 [2nd half]"),
    ])
