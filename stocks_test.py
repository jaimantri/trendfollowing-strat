"""
TEST — do individual stocks help? (with a big survivorship-bias asterisk)
========================================================================

WARNING: this test is SURVIVORSHIP-BIASED and therefore OPTIMISTIC. The stocks
below were chosen in 2026 knowing they survived and mostly thrived since 2007. A
fair test would use point-in-time index membership (stocks that existed THEN,
including ones that later went bust) which we don't have. So read any improvement
here as an UPPER BOUND, not a realistic expectation.
"""

import numpy as np
import pandas as pd
import yfinance as yf

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from metrics import stats
from experiments import period_ret, BULLS

TECH = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL"]
OTHER = ["JPM", "XOM", "JNJ"]
STOCKS = TECH + OTHER


def get_prices_with_stocks():
    prices = download_prices()
    raw = yf.download(STOCKS, start="2007-01-01", end=None, auto_adjust=True, progress=False)["Close"]
    merged = prices.join(raw, how="left")
    return merged


if __name__ == "__main__":
    prices = get_prices_with_stocks()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)

    base = build(prices, assets=CORE9)["levered"]
    idx = base.index
    spy = prices["SPY"].pct_change().reindex(idx).fillna(0.0)

    print("Correlation of each stock to SPY (high = poor diversifier):")
    for s in STOCKS:
        r = prices[s].pct_change().reindex(idx).fillna(0.0)
        c = np.corrcoef(r.values, spy.values)[0, 1]
        print(f"  {s:<7}{c:>6.2f}")
    print()

    universes = {
        "CORE9 (current model)":   CORE9,
        "CORE9 + 8 blue chips":    CORE9 + STOCKS,
        "CORE9 + 5 tech only":     CORE9 + TECH,
    }
    print(f"{'Universe':<26}{'CAGR':>7}{'Sharpe':>7}{'MaxDD':>8}{'Skew':>6}{'AIboom':>8}")
    print("-" * 62)
    for name, assets in universes.items():
        P = build(prices, assets=assets)
        r = P["levered"]; st = stats(r, rf, name)
        ai = period_ret(r, *BULLS["AI 23-26"])
        print(f"{name:<26}{st['CAGR']*100:6.1f}%{st['Sharpe']:7.2f}{st['MaxDD']*100:7.1f}%"
              f"{st['Skew']:6.2f}{ai*100:7.0f}%")
    print("\n(remember: these numbers are survivorship-biased -> optimistic upper bound)")
