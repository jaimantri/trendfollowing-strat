"""
FINAL REPORT — full metric dashboard for the locked model.
Model: CORE9 trend+SPY blend, conviction tilt, 18% vol target, 2.1x cap.
"""
import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY, CORE9
from portfolio import build, FIN_SPREAD
from strategy_v2 import run_strategy, COST_BPS
from metrics import cagr, ann_vol, sharpe, max_drawdown

START = 100_000


def longest_underwater_months(eq):
    new_high = (eq >= eq.cummax()).values
    idx = np.where(new_high)[0]
    gaps = np.diff(idx) if len(idx) > 1 else np.array([0])
    return gaps.max() / 21.0          # trading days -> months


def full_metrics(r, rf, lev=None, sleeve_turn_yr=None):
    eq = (1 + r).cumprod()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    m = (1 + r).resample("ME").prod() - 1
    y = (1 + r).resample("YE").prod() - 1
    ex = r - rf.reindex(r.index).fillna(0)
    downside = ex[ex < 0].std() * np.sqrt(252)
    wins, losses = m[m > 0], m[m < 0]
    mdd = max_drawdown(r)
    d = {
        "Final $ (from $100k)": START * eq.iloc[-1],
        "Total PnL $": START * (eq.iloc[-1] - 1),
        "Total return %": (eq.iloc[-1] - 1) * 100,
        "CAGR %": cagr(r) * 100,
        "Annualized vol %": ann_vol(r) * 100,
        "Sharpe": sharpe(r, rf),
        "Sortino": ex.mean() * 252 / downside,
        "Max drawdown %": mdd * 100,
        "Calmar (CAGR/MaxDD)": cagr(r) / abs(mdd),
        "Recovery factor (ret/MaxDD)": (eq.iloc[-1] - 1) / abs(mdd),
        "Longest underwater (mo)": longest_underwater_months(eq),
        "Skew (monthly)": m.skew(),
        "Best year %": y.max() * 100,
        "Worst year %": y.min() * 100,
        "Win rate days %": (r > 0).mean() * 100,
        "Win rate months %": (m > 0).mean() * 100,
        "Win rate years %": (y > 0).mean() * 100,
        "Expectancy / month %": m.mean() * 100,
        "Avg winning month %": wins.mean() * 100,
        "Avg losing month %": losses.mean() * 100,
        "Win/Loss size ratio": wins.mean() / abs(losses.mean()),
        "Profit factor": wins.sum() / abs(losses.sum()),
    }
    if lev is not None:
        d["Avg leverage"] = lev.mean()
        d["Max leverage"] = lev.max()
        fin = (lev - 1).clip(lower=0).mean() * FIN_SPREAD * 100
        trade = sleeve_turn_yr * (COST_BPS / 1e4) * 100
        d["Trading cost drag %/yr"] = trade
        d["Financing cost drag %/yr"] = fin
        d["Total cost drag %/yr"] = trade + fin
        d["Avg turnover %/yr (sleeve)"] = sleeve_turn_yr * 100
    return d


if __name__ == "__main__":
    prices = download_prices()
    P = build(prices)
    r, rf, spy, lev = P["levered"], P["rf"], P["spy"], P["lev"]

    sleeve = run_strategy(prices, mode="long_flat", assets=CORE9, vol_power=0.0)
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    sturn = sleeve["weights"].diff().abs().sum(axis=1).sum() / yrs

    M = full_metrics(r, rf, lev, sturn)
    S = full_metrics(spy, rf)

    print("=" * 70)
    print(f"FINAL MODEL DASHBOARD   ({r.index[0].date()} -> {r.index[-1].date()}, "
          f"{yrs:.1f} yrs, after all costs)")
    print("=" * 70)
    print(f"{'Metric':<32}{'MODEL':>17}{'SPY':>18}")
    print("-" * 70)
    order = list(M.keys())
    for k in order:
        mv = M[k]; sv = S.get(k, None)
        def fmt(v, k):
            if v is None: return ""
            if "$" in k or "PnL" in k: return f"${v:,.0f}"
            if any(t in k for t in ["Sharpe", "Sortino", "Calmar", "factor",
                                    "ratio", "leverage", "Recovery"]):
                return f"{v:,.2f}"
            if "Skew" in k: return f"{v:.2f}"
            if "(mo)" in k: return f"{v:.0f} mo"
            return f"{v:,.1f}%"
        print(f"{k:<32}{fmt(mv,k):>17}{fmt(sv,k):>18}")
