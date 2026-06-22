"""
Step 5 — PERFORMANCE METRICS vs SPY
===================================

Now we judge the strategy on the three things we actually care about:
Sharpe, CAGR, max-drawdown — plus skew (is it safe to lever?).

Definitions (all stats you already know):
  CAGR      geometric annual growth rate of $1.
  Ann vol   std of daily returns * sqrt(252).
  Sharpe    (mean EXCESS return over cash) / vol, annualized. Reward per unit risk.
  MaxDD     largest peak-to-trough equity drop. SPY's weak spot.
  Calmar    CAGR / |MaxDD|. Return per unit of worst-case pain.
  Skew      asymmetry of returns. POSITIVE = safe to lever; negative = trap.
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from backtest import run_backtest


def cagr(returns):
    eq = (1 + returns).cumprod()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return eq.iloc[-1] ** (1 / yrs) - 1


def ann_vol(returns):
    return returns.std() * np.sqrt(252)


def sharpe(returns, rf):
    excess = returns - rf.reindex(returns.index).fillna(0.0)
    return excess.mean() / returns.std() * np.sqrt(252)


def max_drawdown(returns):
    eq = (1 + returns).cumprod()
    return (eq / eq.cummax() - 1).min()


def stats(returns, rf, name):
    mdd = max_drawdown(returns)
    c = cagr(returns)
    return {
        "name": name,
        "CAGR": c,
        "Vol": ann_vol(returns),
        "Sharpe": sharpe(returns, rf),
        "MaxDD": mdd,
        "Calmar": c / abs(mdd),
        "Skew": returns.skew(),
    }


def show(rows):
    hdr = f"{'Strategy':<22}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>9}{'Calmar':>8}{'Skew':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:<22}{r['CAGR']*100:>7.2f}%{r['Vol']*100:>7.1f}%"
              f"{r['Sharpe']:>8.2f}{r['MaxDD']*100:>8.1f}%{r['Calmar']:>8.2f}{r['Skew']:>8.2f}")


if __name__ == "__main__":
    prices = download_prices()
    bt = run_backtest(prices)
    strat = bt["returns"]

    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    spy = prices["SPY"].pct_change().reindex(strat.index).fillna(0.0)

    rows = [
        stats(strat, rf, "Trend (unlevered)"),
        stats(spy, rf, "SPY buy & hold"),
    ]

    # --- Leverage preview: scale the strategy to SPY's volatility ---
    # Your plan: lever the high-Sharpe alpha to lift CAGR. Here's a peek at what
    # matching SPY's risk level would do (costs/borrow NOT yet modeled -> Phase 2).
    spy_vol = ann_vol(spy)
    L = spy_vol / ann_vol(strat)
    levered = strat * L
    rows.append(stats(levered, rf, f"Trend x{L:.1f} (=SPY vol)"))

    print("=== PERFORMANCE: 2008-2026, after costs ===\n")
    show(rows)
    print(f"\nLeverage to match SPY's {spy_vol*100:.1f}% vol: {L:.2f}x")
    print("(Phase-2 preview only: borrowing cost & margin rules not yet modeled.)")
