"""
FUTURES-UNIVERSE TEST — does broad market breadth raise the model's Sharpe?
=========================================================================

Pro CTAs run 50-100 markets to push Sharpe ~1.0+. We approximate that breadth with
ETFs spanning the genuinely-uncorrelated drivers a futures universe adds:
  currencies (FXE/FXY/UUP), intl/EM bonds (EMB/BWX), single commodities
  (USO/UNG/DBA/DBB/SLV). We test each group's marginal effect vs CORE9.
Keep the winner only if it actually helps (Sharpe up, no worse drawdown).
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from strategy_v2 import run_strategy
from metrics import stats

EXTRA = ["FXE", "FXY", "UUP", "EMB", "BWX"]   # not in the base cache
CURR = ["FXE", "FXY", "UUP"]
INTLB = ["EMB", "BWX"]
COMMOD = ["USO", "UNG", "DBA", "DBB", "SLV"]   # already in base cache


def get_prices():
    base = download_prices()
    cache = "futures_extra.csv"
    if os.path.exists(cache):
        ex = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        ex = yf.download(EXTRA, start="2007-01-01", auto_adjust=True, progress=False)["Close"]
        ex.to_csv(cache)
    return base.join(ex, how="left")


if __name__ == "__main__":
    prices = get_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)
    model = build(prices, assets=CORE9)["levered"]

    universes = {
        "CORE9 (current)":        CORE9,
        "+ currencies":           CORE9 + CURR,
        "+ intl/EM bonds":        CORE9 + INTLB,
        "+ commodities":          CORE9 + COMMOD,
        "+ EVERYTHING (futures)": CORE9 + CURR + INTLB + COMMOD,
    }

    # correlations of each new group to the current model (diversification check)
    print("Avg correlation of new markets to the CORE9 model (low = good):")
    for grp, name in [(CURR, "currencies"), (INTLB, "intl/EM bonds"), (COMMOD, "commodities")]:
        cs = []
        for a in grp:
            s = prices[a].pct_change().reindex(model.index).fillna(0.0)
            cs.append(np.corrcoef(s.values, model.values)[0, 1])
        print(f"  {name:<14} {np.mean(cs):+.2f}")

    print(f"\n{'Universe':<24}{'n':>4}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>8}{'SleeveSh':>10}")
    print("-" * 62)
    for name, assets in universes.items():
        r = build(prices, assets=assets)["levered"]
        sl = run_strategy(prices, mode="long_flat", assets=assets, vol_power=0.0)["returns"]
        s = stats(r, rf, ""); ssl = stats(sl, rf, "")
        print(f"{name:<24}{len(assets):>4}{s['CAGR']*100:7.1f}%{s['Sharpe']:8.2f}"
              f"{s['MaxDD']*100:7.1f}%{ssl['Sharpe']:10.2f}")
    print("\n(SleeveSh = unlevered trend-sleeve Sharpe, where diversification shows most)")
