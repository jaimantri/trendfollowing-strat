"""
REGIME ROBUSTNESS — does an inflation sleeve give the model forward validity?
============================================================================

Full-sample averages hide regime dependence. A forward-robust model should work
across DIFFERENT regimes, not just on average. We split history into three
regimes and ask: does adding an inflation-sensitive commodity sleeve make the
model MORE CONSISTENT across regimes (lower Sharpe dispersion), even if it costs
a little on the full-sample average?

Honest framing: this is INSURANCE. We expect it to cost something in the
disinflationary bull and pay off in inflation. The question is whether the
trade-off improves worst-regime / forward robustness. Caveat: we only have ONE
inflation episode (2021-22), so this leans on economic theory (commodities are
THE inflation hedge; 100+yr of CTA evidence) as much as on the n=1 data.
"""

import numpy as np
import pandas as pd

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from metrics import stats

INFLATION_SLEEVE = ["USO", "DBA", "DBB", "SLV"]   # energy, agri, base metals, silver

REGIMES = {
    "Post-GFC 08-13":      ("2008-01-01", "2013-12-31"),
    "Disinfl bull 14-21":  ("2014-01-01", "2021-12-31"),
    "New regime 22-26":    ("2022-01-01", "2026-06-18"),
}
UNIVERSES = {
    "CORE9 (current)":      CORE9,
    "CORE9 + commodities":  CORE9 + INFLATION_SLEEVE,
}


if __name__ == "__main__":
    prices = download_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)

    results = {}
    for uname, assets in UNIVERSES.items():
        r = build(prices, assets=assets)["levered"]
        results[uname] = r

    for uname, r in results.items():
        print(f"=== {uname} ===")
        print(f"  {'regime':<22}{'CAGR':>7}{'Sharpe':>8}{'MaxDD':>8}")
        sharpes = []
        for rname, (a, b) in REGIMES.items():
            s = stats(r.loc[a:b], rf, "")
            sharpes.append(s["Sharpe"])
            print(f"  {rname:<22}{s['CAGR']*100:6.1f}%{s['Sharpe']:8.2f}{s['MaxDD']*100:7.1f}%")
        full = stats(r, rf, "")
        print(f"  {'FULL 08-26':<22}{full['CAGR']*100:6.1f}%{full['Sharpe']:8.2f}{full['MaxDD']*100:7.1f}%")
        print(f"  --> cross-regime Sharpe: worst {min(sharpes):.2f}, "
              f"dispersion (std) {np.std(sharpes):.2f}\n")

    # head-to-head on the two things that matter for forward validity
    print("=== FORWARD-VALIDITY SCORECARD ===")
    rf_ = rf
    for uname, r in results.items():
        new = stats(r.loc["2022-01-01":], rf_, "")
        sharpes = [stats(r.loc[a:b], rf_, "")["Sharpe"] for a, b in REGIMES.values()]
        print(f"  {uname:<22} new-regime Sharpe {new['Sharpe']:.2f} | "
              f"worst-regime {min(sharpes):.2f} | dispersion {np.std(sharpes):.2f}")
