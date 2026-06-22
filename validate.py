"""
Step 6 — BIAS GUARDS (out-of-sample, parameter robustness, crisis stress)
========================================================================

A backtest that looks good on ONE setting over ONE period proves nothing. This
suite attacks the baseline three ways. If the edge survives all three, it's far
more likely to be real than curve-fit.

  1) OUT-OF-SAMPLE SPLIT: cut history in half. Does the edge appear in BOTH
     halves? An edge that only lives in one half is luck or a one-off regime.

  2) PARAMETER ROBUSTNESS: re-run across a grid of lookbacks / vol windows /
     vol targets. A REAL edge is a broad plateau (most settings work). A curve-
     fit edge is a lonely spike (only my hand-picked numbers work).

  3) CRISIS STRESS: check the drawdown protection shows up in EVERY major
     selloff, not just on average. This is the whole reason we built it.
"""

import itertools
import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from backtest import run_backtest
from metrics import stats, show, max_drawdown


def oos_split(strat, spy, rf):
    """Compare metrics in the first vs second half of history (Section 1)."""
    mid = strat.index[len(strat) // 2]
    print("=== 1. OUT-OF-SAMPLE SPLIT (does the edge persist?) ===\n")
    for label, sl in [("1st half", slice(None, mid)), ("2nd half", slice(mid, None))]:
        rows = [
            stats(strat.loc[sl], rf, f"Trend  [{label}]"),
            stats(spy.loc[sl], rf, f"SPY    [{label}]"),
        ]
        print(f"  {strat.loc[sl].index[0].date()} -> {strat.loc[sl].index[-1].date()}")
        show(rows)
        print()


def parameter_robustness(prices, spy_sharpe, spy_mdd):
    """Sweep a grid of settings; summarize the distribution of outcomes (Section 2)."""
    lookback_grid = [
        {"3m": 63, "6m": 126, "12m": 252},   # baseline
        {"1m": 21, "3m": 63, "6m": 126},     # faster
        {"6m": 126, "12m": 252},             # slower
        {"12m": 252},                        # single long lookback
        {"3m": 63, "9m": 189, "12m": 252},   # shifted
    ]
    vol_windows = [42, 63, 126]
    vol_targets = [0.08, 0.10, 0.12]

    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    results = []
    for lb, vw, tv in itertools.product(lookback_grid, vol_windows, vol_targets):
        bt = run_backtest(prices, lookbacks=lb, vol_window=vw, target_vol=tv)
        r = bt["returns"]
        results.append({
            "sharpe": stats(r, rf, "")["Sharpe"],
            "maxdd": max_drawdown(r),
        })
    res = pd.DataFrame(results)

    print("=== 2. PARAMETER ROBUSTNESS ({} configs) ===\n".format(len(res)))
    print(f"  Sharpe : min {res.sharpe.min():.2f} | median {res.sharpe.median():.2f} "
          f"| max {res.sharpe.max():.2f}")
    print(f"  MaxDD  : best {res.maxdd.max()*100:.1f}% | median {res.maxdd.median()*100:.1f}% "
          f"| worst {res.maxdd.min()*100:.1f}%")
    pct_beat_sharpe = (res.sharpe > spy_sharpe).mean() * 100
    pct_beat_dd = (res.maxdd > spy_mdd).mean() * 100  # less negative = better
    print(f"  % of configs beating SPY Sharpe ({spy_sharpe:.2f}): {pct_beat_sharpe:.0f}%")
    print(f"  % of configs with smaller maxDD than SPY ({spy_mdd*100:.0f}%): {pct_beat_dd:.0f}%")
    print("  -> Broad success across settings = robust, not curve-fit.\n")


def crisis_stress(strat, spy):
    """Strategy vs SPY total return through named selloffs (Section 3)."""
    crises = {
        "GFC 2008-09":   ("2008-05-01", "2009-03-09"),
        "Euro/2011":     ("2011-05-01", "2011-10-03"),
        "Q4 2018":       ("2018-10-01", "2018-12-24"),
        "COVID 2020":    ("2020-02-19", "2020-03-23"),
        "2022 bear":     ("2022-01-03", "2022-10-12"),
    }
    print("=== 3. CRISIS STRESS TEST (total return through each selloff) ===\n")
    print(f"  {'Window':<14}{'Trend':>9}{'SPY':>9}{'Edge':>9}")
    print("  " + "-" * 41)
    for name, (a, b) in crises.items():
        s = (1 + strat.loc[a:b]).prod() - 1
        m = (1 + spy.loc[a:b]).prod() - 1
        print(f"  {name:<14}{s*100:>8.1f}%{m*100:>8.1f}%{(s-m)*100:>8.1f}%")
    print("  -> Positive 'Edge' in crises = the crash protection is real.\n")


if __name__ == "__main__":
    prices = download_prices()
    bt = run_backtest(prices)
    strat = bt["returns"]
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    spy = prices["SPY"].pct_change().reindex(strat.index).fillna(0.0)

    spy_stats = stats(spy, rf, "SPY")

    oos_split(strat, spy, rf)
    parameter_robustness(prices, spy_stats["Sharpe"], spy_stats["MaxDD"])
    crisis_stress(strat, spy)
