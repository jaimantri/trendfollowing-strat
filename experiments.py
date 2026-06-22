"""
EXPERIMENTS — does expanding the universe / lever #1 / lever #2 beat our model?
==============================================================================

Controlled A/B vs the current model (CORE9 universe, full risk parity vol_power=1,
14% vol target). Each variant is run as the FULL levered blend (portfolio.build),
and judged on three things at once:

  QUALITY  : full-period Sharpe / CAGR / MaxDD / skew (is it a better strategy?)
  BULL     : total return in two bull runs (2017-2019; 2023-2026 AI boom) vs SPY
             -> the user's goal: participate more in bull markets
  CRISIS   : total return in GFC / COVID / 2022 vs SPY
             -> the cost: how much crash protection do we give back?

A change only "wins" if it improves quality or bull-capture WITHOUT wrecking the
crisis protection that is the core edge.
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY, UNIVERSE, CORE9
from portfolio import build
from metrics import stats

FULL = list(UNIVERSE.keys())   # all 14 assets

BULLS = {"Bull 17-19": ("2017-01-01", "2019-12-31"),
         "AI 23-26":   ("2023-01-01", "2026-06-18")}
CRISES = {"GFC 08": ("2008-05-01", "2009-03-09"),
          "COVID 20": ("2020-02-19", "2020-03-23"),
          "Bear 22": ("2022-01-03", "2022-10-12")}


def period_ret(r, a, b):
    return (1 + r.loc[a:b]).prod() - 1


def run_variant(prices, label, **kw):
    P = build(prices, max_lev=3.0, **kw)
    r, rf, spy = P["levered"], P["rf"], P["spy"]
    st = stats(r, rf, label)
    bulls = {k: period_ret(r, *v) for k, v in BULLS.items()}
    crises = {k: period_ret(r, *v) for k, v in CRISES.items()}
    return st, bulls, crises, spy


if __name__ == "__main__":
    prices = download_prices()

    variants = [
        ("Baseline (CORE9, p=1, 14%)",  dict(assets=CORE9, vol_power=1.0, target_vol=0.14)),
        ("Expanded universe (14)",       dict(assets=FULL,  vol_power=1.0, target_vol=0.14)),
        ("#1 Trend-tilt (p=0.5)",        dict(assets=CORE9, vol_power=0.5, target_vol=0.14)),
        ("#1 Strong tilt (p=0.0)",       dict(assets=CORE9, vol_power=0.0, target_vol=0.14)),
        ("#2 Higher vol target (20%)",   dict(assets=CORE9, vol_power=1.0, target_vol=0.20)),
        ("Combo (14 + p=0.5 + 18%)",     dict(assets=FULL,  vol_power=0.5, target_vol=0.18)),
    ]

    results = [run_variant(prices, lbl, **kw) for lbl, kw in variants]
    spy = results[0][3]
    rf = download_prices()[CASH_PROXY].pct_change().fillna(0.0)
    spy_st = stats(spy, rf, "SPY")

    # ---- QUALITY table ----
    print("=== QUALITY (full period 2008-2026, levered blend, after costs) ===")
    print(f"{'Variant':<30}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>9}{'Skew':>7}")
    print("-" * 62)
    print(f"{'SPY benchmark':<30}{spy_st['CAGR']*100:>7.1f}%{spy_st['Sharpe']:>8.2f}"
          f"{spy_st['MaxDD']*100:>8.1f}%{spy_st['Skew']:>7.2f}")
    for st, _, _, _ in results:
        print(f"{st['name']:<30}{st['CAGR']*100:>7.1f}%{st['Sharpe']:>8.2f}"
              f"{st['MaxDD']*100:>8.1f}%{st['Skew']:>7.2f}")

    # ---- BULL capture ----
    print("\n=== BULL CAPTURE (total return; >SPY = beats SPY in the bull) ===")
    print(f"{'Variant':<30}" + "".join(f"{k:>12}" for k in BULLS))
    print(f"{'SPY':<30}" + "".join(f"{period_ret(spy,*v)*100:>11.1f}%" for v in BULLS.values()))
    for _, bulls, _, _ in results:
        st = next(s for s, b, c, sp in results if b is bulls)
        print(f"{st['name']:<30}" + "".join(f"{bulls[k]*100:>11.1f}%" for k in BULLS))

    # ---- CRISIS cost ----
    print("\n=== CRISIS COST (total return; less negative than SPY = protection kept) ===")
    print(f"{'Variant':<30}" + "".join(f"{k:>11}" for k in CRISES))
    print(f"{'SPY':<30}" + "".join(f"{period_ret(spy,*v)*100:>10.1f}%" for v in CRISES.values()))
    for st, _, crises, _ in results:
        print(f"{st['name']:<30}" + "".join(f"{crises[k]*100:>10.1f}%" for k in CRISES))
