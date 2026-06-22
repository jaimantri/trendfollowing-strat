"""
OVERFITTING AUDIT — is the model fit to historical noise?
=========================================================

A curve-fit strategy works only at its exact hand-picked settings and over its
exact sample. A robust one works across a broad range of settings and across many
sub-periods. We test three ways:

  1) PARAMETER PLATEAU: sweep the real knobs (vol_power, vol target, leverage cap,
     lookbacks). If results are a broad plateau (most settings still beat SPY),
     the edge isn't a lucky spike. If only our exact numbers work, it's overfit.

  2) ROLLING STABILITY: 3-year rolling Sharpe through time. A robust edge shows up
     in most independent windows, not just on the full-sample average.

  3) RANDOM CONFIGS: pick random *reasonable* settings; what fraction still beat
     SPY? High fraction = the edge is in the method, not the tuning.
"""

import itertools
import numpy as np
import pandas as pd

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from metrics import stats, sharpe, max_drawdown

LB_SETS = [
    {"3m": 63, "6m": 126, "12m": 252},   # default
    {"1m": 21, "3m": 63, "6m": 126},     # faster
    {"6m": 126, "12m": 252},             # slower
    {"3m": 63, "12m": 252},              # two-horizon
    {"4m": 84, "8m": 168, "12m": 252},   # shifted
]


if __name__ == "__main__":
    prices = download_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    spy = build(prices)["spy"]
    spy_sh, spy_dd = sharpe(spy, rf), max_drawdown(spy)
    print(f"Benchmark SPY: Sharpe {spy_sh:.2f}, MaxDD {spy_dd*100:.0f}%\n")

    # ---- 1 & 3: full grid over the real knobs ----
    grid = list(itertools.product([0.0, 0.5, 1.0],          # vol_power
                                  [0.12, 0.14, 0.16, 0.18, 0.20],  # target_vol
                                  [1.5, 2.0, 2.5],          # max_lev
                                  LB_SETS))
    shs, dds, cagrs = [], [], []
    for vp, tv, cap, lb in grid:
        r = build(prices, target_vol=tv, max_lev=cap, vol_power=vp, lookbacks=lb)["levered"]
        s = stats(r, rf, "")
        shs.append(s["Sharpe"]); dds.append(s["MaxDD"]); cagrs.append(s["CAGR"])
    shs, dds, cagrs = np.array(shs), np.array(dds), np.array(cagrs)

    print(f"=== 1+3. PARAMETER ROBUSTNESS ({len(grid)} configs) ===")
    print(f"  Sharpe : min {shs.min():.2f} | median {np.median(shs):.2f} | max {shs.max():.2f}")
    print(f"  CAGR   : min {cagrs.min()*100:.1f}% | median {np.median(cagrs)*100:.1f}% "
          f"| max {cagrs.max()*100:.1f}%")
    print(f"  % beating SPY Sharpe : {(shs > spy_sh).mean()*100:.0f}%")
    print(f"  % with smaller MaxDD : {(dds > spy_dd).mean()*100:.0f}%")
    print(f"  % beating SPY on BOTH: {((shs>spy_sh)&(dds>spy_dd)).mean()*100:.0f}%")
    print("  -> broad success = robust; the chosen config is one of many that work.\n")

    # ---- 2: rolling 3-year Sharpe stability ----
    r = build(prices)["levered"]
    ex_m, ex_s = (r - rf), (spy - rf)
    win = 756  # ~3 trading years
    roll_m = ex_m.rolling(win).mean() / r.rolling(win).std() * np.sqrt(252)
    roll_s = ex_s.rolling(win).mean() / spy.rolling(win).std() * np.sqrt(252)
    both = pd.concat([roll_m, roll_s], axis=1).dropna()
    both.columns = ["model", "spy"]
    print("=== 2. ROLLING 3-YEAR SHARPE STABILITY ===")
    print(f"  Model rolling Sharpe: min {both.model.min():.2f} | median "
          f"{both.model.median():.2f} | max {both.model.max():.2f}")
    print(f"  % of 3y windows model Sharpe > 0     : {(both.model > 0).mean()*100:.0f}%")
    print(f"  % of 3y windows model Sharpe > SPY's : {(both.model > both.spy).mean()*100:.0f}%")
    print("  -> positive & beating SPY in most windows = not a one-period fluke.")
