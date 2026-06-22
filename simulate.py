"""
SIMULATION — $100k through history, and an honest 10-year forward projection
============================================================================

Part 1: feed $100,000 through the actual model over 2008-2026 and report the
full analysis dashboard (vs the same $100k in SPY).

Part 2: project 10 years forward. This CANNOT be a single number — the future is
uncertain. We run a Monte Carlo: resample the model's own historical monthly
returns in 12-month blocks (preserves momentum/drawdown clustering), build 10,000
possible 10-year paths, and report the DISTRIBUTION of outcomes. We also show a
"haircut" scenario because backtested returns almost always overstate the future.
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from portfolio import build
from metrics import stats, cagr, ann_vol, sharpe, max_drawdown

START = 100_000


def underwater_months(r):
    eq = (1 + r).cumprod(); peak = eq.cummax(); dd = eq / peak - 1
    trough = dd.idxmin(); pk = eq.loc[:trough].idxmax()
    rec = eq.loc[trough:][eq.loc[trough:] >= eq.loc[pk]]
    return (rec.index[0] - pk).days / 30.4 if len(rec) else np.nan


def dashboard(r, rf, name):
    eq = (1 + r).cumprod()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    yearly = (1 + r).resample("YE").prod() - 1
    monthly = (1 + r).resample("ME").prod() - 1
    print(f"\n--- {name} ---")
    print(f"  Start  ${START:,.0f}  ->  End  ${START*eq.iloc[-1]:,.0f}")
    print(f"  Total return     : {(eq.iloc[-1]-1)*100:,.0f}%   ({eq.iloc[-1]:.1f}x your money)")
    print(f"  CAGR             : {cagr(r)*100:.2f}%")
    print(f"  Annualized vol   : {ann_vol(r)*100:.1f}%")
    print(f"  Sharpe           : {sharpe(r, rf):.2f}")
    print(f"  Max drawdown     : {max_drawdown(r)*100:.1f}%   (worst $ peak-to-trough)")
    print(f"  Calmar           : {cagr(r)/abs(max_drawdown(r)):.2f}")
    print(f"  Return skew      : {r.skew():.2f}")
    print(f"  Best year        : {yearly.max()*100:+.1f}%   Worst year: {yearly.min()*100:+.1f}%")
    print(f"  % positive months: {(monthly>0).mean()*100:.0f}%")
    print(f"  Longest underwater: {underwater_months(r):.0f} months")


def montecarlo(r, label, years=10, n=10000, block=12, haircut_annual=0.0):
    monthly = ((1 + r).resample("ME").prod() - 1).values
    monthly = monthly - haircut_annual / 12.0
    H = years * 12
    rng = np.random.default_rng(42)
    terminals = np.empty(n)
    for i in range(n):
        seq = []
        while len(seq) < H:
            s = rng.integers(0, len(monthly) - block)
            seq.extend(monthly[s:s + block])
        terminals[i] = START * np.prod(1 + np.array(seq[:H]))
    pct = lambda p: np.percentile(terminals, p)
    ann = lambda v: (v / START) ** (1 / years) - 1
    print(f"\n  {label}")
    print(f"    Worst 5%  : ${pct(5):>11,.0f}   ({ann(pct(5))*100:+.1f}%/yr)")
    print(f"    25th      : ${pct(25):>11,.0f}   ({ann(pct(25))*100:+.1f}%/yr)")
    print(f"    Median    : ${pct(50):>11,.0f}   ({ann(pct(50))*100:+.1f}%/yr)")
    print(f"    75th      : ${pct(75):>11,.0f}   ({ann(pct(75))*100:+.1f}%/yr)")
    print(f"    Best 5%   : ${pct(95):>11,.0f}   ({ann(pct(95))*100:+.1f}%/yr)")
    print(f"    Prob. of losing money over {years}y: {(terminals < START).mean()*100:.1f}%")
    return terminals


if __name__ == "__main__":
    prices = download_prices()
    P = build(prices)                 # locked model, now 2.1x cap
    rf = P["rf"]
    model = P["levered"]
    spy = P["spy"]

    print("=" * 64)
    print("PART 1 — $100,000 THROUGH HISTORY (2008-2026, after all costs)")
    print("=" * 64)
    dashboard(model, rf, "THE MODEL (trend+SPY blend, 18% vol, 2.1x cap)")
    dashboard(spy, rf, "SPY buy & hold (same $100k)")

    print("\n" + "=" * 64)
    print("PART 2 — 10-YEAR FORWARD PROJECTION (Monte Carlo, 10,000 paths)")
    print("=" * 64)
    print("Resampling the model's own monthly returns in 12-month blocks.")
    montecarlo(model, "MODEL — assuming future = past (optimistic):")
    montecarlo(model, "MODEL — with a 3%/yr haircut (more realistic):", haircut_annual=0.03)
    montecarlo(spy, "SPY — for comparison (future = past):")
