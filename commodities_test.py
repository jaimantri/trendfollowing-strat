"""
TEST — do single commodities (oil/gas/agri/base-metals) improve the model?
=========================================================================

Thesis: unlike the equity-flavored ETFs that hurt (QQQ/IWM/HYG ~0.9 corr to SPY),
individual commodities are genuinely uncorrelated to stocks/bonds AND to each
other, and they trend hard. So adding them as SEPARATE markets (instead of blended
inside DBC) should give the trend sleeve more uncorrelated trends to ride -> higher
sleeve Sharpe -> better blend. We test it instead of assuming.
"""

import numpy as np
import pandas as pd

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from metrics import stats
from experiments import period_ret, BULLS

SINGLES = ["USO", "UNG", "DBA", "DBB", "SLV"]

UNIVERSES = {
    "CORE9 (current model)":      CORE9,
    "CORE9 + 5 singles":          CORE9 + SINGLES,
    "CORE9 + singles, no DBC":    [a for a in CORE9 if a != "DBC"] + SINGLES,
    "CORE9 + oil+metals only":    CORE9 + ["USO", "DBB"],
}


if __name__ == "__main__":
    prices = download_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)

    # --- 1. Are the singles actually uncorrelated? (the thesis check) ---
    base_model = build(prices, assets=CORE9)["levered"]
    idx = base_model.index
    print("Correlation of each single commodity to SPY and to the CORE9 model:")
    print(f"  {'asset':<8}{'corr_SPY':>10}{'corr_model':>12}")
    for a in SINGLES:
        r = prices[a].pct_change().reindex(idx).fillna(0.0)
        cs = np.corrcoef(r.values, prices['SPY'].pct_change().reindex(idx).fillna(0).values)[0, 1]
        cm = np.corrcoef(r.values, base_model.values)[0, 1]
        print(f"  {a:<8}{cs:>10.2f}{cm:>12.2f}")
    print("  (compare: the rejected QQQ/IWM/HYG were ~0.8-0.9 to SPY)\n")

    # --- 2. Does adding them improve the full model? ---
    print(f"{'Universe':<28}{'CAGR':>7}{'Sharpe':>7}{'MaxDD':>8}{'Skew':>6}{'AIboom':>8}")
    print("-" * 64)
    for name, assets in UNIVERSES.items():
        P = build(prices, assets=assets)
        r = P["levered"]; st = stats(r, rf, name)
        ai = period_ret(r, *BULLS["AI 23-26"])
        print(f"{name:<28}{st['CAGR']*100:6.1f}%{st['Sharpe']:7.2f}{st['MaxDD']*100:7.1f}%"
              f"{st['Skew']:6.2f}{ai*100:7.0f}%")

    # also the trend sleeve alone (where the diversification should show up most)
    print("\nTrend SLEEVE only (unlevered) — where added diversification helps most:")
    print(f"{'Universe':<28}{'CAGR':>7}{'Sharpe':>7}{'MaxDD':>8}")
    print("-" * 51)
    from strategy_v2 import run_strategy
    for name, assets in UNIVERSES.items():
        r = run_strategy(prices, mode="long_flat", assets=assets, vol_power=0.0)["returns"]
        st = stats(r, rf, name)
        print(f"{name:<28}{st['CAGR']*100:6.1f}%{st['Sharpe']:7.2f}{st['MaxDD']*100:7.1f}%")
