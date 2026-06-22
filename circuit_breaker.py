"""
DRAWDOWN CIRCUIT-BREAKER — test only (does NOT change portfolio.py)
==================================================================

Idea: when the STRATEGY ITSELF draws down past a threshold, automatically cut
leverage; restore it as the strategy recovers. This defends against a slow-bleed
regime that vol-targeting alone doesn't catch (vol can stay moderate while the
strategy grinds lower).

What it CAN'T do: stop an instantaneous overnight gap (only a lower leverage cap
helps there). It's protection against deepening/persistent drawdowns, not shocks.

The breaker is fully causal/walk-forward: today's leverage uses only the drawdown
observed through yesterday's close.

The de-risk curve (factor multiplies the base target leverage):
    drawdown shallower than `thresh`      -> factor 1.0 (full risk)
    between `thresh` and `full`           -> ramp linearly down
    deeper than `full`                    -> factor `floor` (min risk)

TRADE-OFF TO WATCH: cutting risk after a drop = "selling low", which can reduce
CAGR and slow recovery (you're de-risked when the bounce comes). We measure
whether the drawdown improvement is worth that cost.
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from portfolio import build, FIN_SPREAD
from metrics import stats


def simulate_cb(blend, lev, rf, thresh=0.15, full=0.30, floor=0.3, fin=FIN_SPREAD):
    """Re-simulate the levered blend with a drawdown circuit-breaker on leverage."""
    idx = blend.index
    be = (blend - rf).reindex(idx).fillna(0.0).values     # blend excess over cash
    rfv = rf.reindex(idx).fillna(0.0).values
    lv = lev.reindex(idx).fillna(1.0).values

    rets = np.empty(len(idx))
    eq, peak, factor = 1.0, 1.0, 1.0
    for i in range(len(idx)):
        eff = lv[i] * factor                              # factor set by prior dd
        rets[i] = rfv[i] + eff * be[i] - max(eff - 1.0, 0.0) * (fin / 252)
        eq *= (1 + rets[i])
        peak = max(peak, eq)
        dd = -(eq / peak - 1.0)                            # current drawdown (>=0)
        if dd <= thresh:
            factor = 1.0
        else:
            factor = min(1.0, max(floor, 1 - (dd - thresh) / (full - thresh)))
    return pd.Series(rets, index=idx)


def recovery(r):
    eq = (1 + r).cumprod(); peak = eq.cummax(); dd = eq / peak - 1
    trough = dd.idxmin(); pk = eq.loc[:trough].idxmax(); pv = eq.loc[pk]
    rec = eq.loc[trough:][eq.loc[trough:] >= pv]
    uw = (rec.index[0] - pk).days / 30.4 if len(rec) else np.nan
    return dd.min(), uw, r.rolling(21).sum().min()


if __name__ == "__main__":
    from experiments import period_ret, BULLS
    prices = download_prices()
    P = build(prices)                       # current locked model (2.0x cap, 18%, CORE9)
    blend, lev, rf = P["blend"], P["lev"], P["rf"]
    base = P["levered"]

    configs = {
        "No breaker (current)":  None,
        "CB -15%/-30% floor0.3": dict(thresh=0.15, full=0.30, floor=0.3),
        "CB -10%/-25% floor0.3": dict(thresh=0.10, full=0.25, floor=0.3),
        "CB -15%/-30% floor0.5": dict(thresh=0.15, full=0.30, floor=0.5),
        "CB -20%/-35% floor0.2": dict(thresh=0.20, full=0.35, floor=0.2),
    }

    print(f"{'Config':<24}{'CAGR':>7}{'Sharpe':>7}{'MaxDD':>8}{'Skew':>6}"
          f"{'AIboom':>8}{'underwtr':>9}{'worstMo':>8}")
    print("-" * 72)
    for name, kw in configs.items():
        r = base if kw is None else simulate_cb(blend, lev, rf, **kw)
        st = stats(r, rf, name)
        md, uw, wm = recovery(r)
        ai = period_ret(r, *BULLS["AI 23-26"])
        print(f"{name:<24}{st['CAGR']*100:6.1f}%{st['Sharpe']:7.2f}{md*100:7.1f}%"
              f"{st['Skew']:6.2f}{ai*100:7.0f}%{uw:8.0f}mo{wm*100:7.1f}%")
