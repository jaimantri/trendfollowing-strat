"""
IMPROVED STRATEGY — Path A (long/flat) vs Path B (long/short)
============================================================

Two upgrades over the baseline, plus a mode switch so we can compare the two
philosophies head-to-head on the SAME engine (fair fight).

UPGRADE 1 — CONTINUOUS CONVICTION instead of a binary in/out gate.
   Baseline collapsed the trend score to {trade / cash} at a 0.5 cutoff. Now we
   build a NET signal in [-1, +1]:
       net_i = average over lookbacks of sign(trailing_return)
   net = +1 means "up on every horizon" (max long conviction); net = -1 means
   "down on every horizon" (max short conviction); 0 = no trend. Sizing scales
   with |net|, so we lean in harder when the trend is unanimous. This uses
   information the 0.5 gate threw away.

UPGRADE 2 — MODE:
   * 'long_flat' (Path A): position_i = max(net_i, 0). Downtrenders -> cash.
   * 'long_short' (Path B): position_i = net_i. Downtrenders are SHORTED, so the
     book can PROFIT in crashes -> restores positive skew + crisis alpha, the
     property that makes leverage safe.

Everything else (inverse-vol weighting, vol targeting, monthly rebalance, costs,
look-ahead shift) is identical to the baseline engine, so any difference in
results is due to the signal/mode change, not plumbing.
"""

import numpy as np
import pandas as pd

from data import download_prices, UNIVERSE, CASH_PROXY
from backtest import last_trading_day_each_month
from sizing import VOL_WINDOW, ANNUALIZE

LOOKBACKS = {"3m": 63, "6m": 126, "12m": 252}
SKIP_DAYS = 0                 # skip-month tested & HURT here (see signals.py note)
COST_BPS = 5
SHORT_BORROW_BPS_PER_YR = 50  # ~0.5%/yr to hold a short. Realistic for liquid ETFs.


def net_signal(prices, lookbacks=LOOKBACKS, skip=SKIP_DAYS, assets=None):
    """Net trend conviction per asset per day, in [-1, +1] (see UPGRADE 1).

    Uses the skip-month convention: each lookback spans [t-days, t-skip], leaving
    out the most recent ~21 days, which exhibit short-term reversal.
    """
    if assets is None:
        assets = [c for c in prices.columns if c in UNIVERSE]
    px = prices[assets]
    votes = []
    for days in lookbacks.values():
        trailing = px.shift(skip) / px.shift(days) - 1.0   # [t-days, t-skip]
        votes.append(np.sign(trailing))   # +1 up, -1 down, 0 flat
    return sum(votes) / len(votes)


def run_strategy(prices, mode="long_short", lookbacks=LOOKBACKS, skip=SKIP_DAYS,
                 vol_window=VOL_WINDOW, target_vol=0.10, max_gross=1.0,
                 cost_bps=COST_BPS, assets=None, vol_power=1.0, clip_daily=None,
                 rebal_every=None):
    """vol_power tunes the equity tilt: 1.0 = full risk parity (calm assets get
    big weights); 0.0 = weight by trend conviction only (no vol penalty, so
    high-vol equities aren't underweighted -> more bull participation). Values in
    between trade bull-capture vs balance."""
    if assets is None:
        assets = [c for c in prices.columns if c in UNIVERSE]
    daily_ret = prices[assets].pct_change()
    if clip_daily is not None:                 # winsorize to kill bad-data spikes
        daily_ret = daily_ret.clip(-clip_daily, clip_daily)
    cash_ret = prices[CASH_PROXY].pct_change().fillna(0.0)
    sig = net_signal(prices, lookbacks, skip=skip, assets=assets)

    warmup = max(lookbacks.values()) + vol_window
    if rebal_every is None:                       # monthly (default)
        rebal = last_trading_day_each_month(daily_ret.index)
    else:                                          # every N trading days
        rebal = daily_ret.index[warmup::rebal_every]
    rebal = rebal[rebal >= daily_ret.index[warmup]]

    W = pd.DataFrame(0.0, index=rebal, columns=assets)
    for date in rebal:
        s = sig.loc[date].copy()
        pos = s if mode == "long_short" else s.clip(lower=0.0)   # the mode switch

        window = daily_ret.loc[:date, assets].tail(vol_window)
        vols = (window.std() * ANNUALIZE).replace(0, np.nan)

        raw = (pos / vols**vol_power).fillna(0.0)  # conviction / vol^p  (p tilts equity)
        gross = raw.abs().sum()
        if gross == 0:
            continue
        w = raw / gross                            # normalize by gross exposure

        # scale toward target vol (cov captures co-movement -> rewards diversification)
        cov = window.cov() * 252
        port_vol = np.sqrt(max(float(w.values @ cov.values @ w.values), 1e-12))
        w *= min(max_gross, target_vol / port_vol)
        W.loc[date] = w

    daily_w = W.reindex(daily_ret.index).ffill().shift(1).fillna(0.0)

    invested = (daily_w * daily_ret).sum(axis=1)
    net_exposure = daily_w.sum(axis=1)
    cash_weight = 1.0 - net_exposure              # can exceed 1 if net short
    gross_ret = invested + cash_weight * cash_ret

    # costs: turnover (rebalancing) + borrow on the short leg
    turnover = daily_w.diff().abs().sum(axis=1)
    short_exposure = daily_w.clip(upper=0).abs().sum(axis=1)
    borrow = short_exposure * (SHORT_BORROW_BPS_PER_YR / 1e4) / 252
    net_ret = gross_ret - turnover * (cost_bps / 1e4) - borrow

    net_ret = net_ret.loc[rebal[0]:]
    return {"returns": net_ret, "equity": (1 + net_ret).cumprod(), "weights": daily_w}


if __name__ == "__main__":
    from metrics import stats, show, max_drawdown
    from backtest import run_backtest

    prices = download_prices()
    rf = prices[CASH_PROXY].pct_change().fillna(0.0)

    base = run_backtest(prices)["returns"]
    pathA = run_strategy(prices, mode="long_flat")["returns"]
    pathB = run_strategy(prices, mode="long_short")["returns"]
    idx = base.index
    spy = prices["SPY"].pct_change().reindex(idx).fillna(0.0)

    def block(title, sl):
        print(f"\n=== {title} ===")
        show([
            stats(base.loc[sl], rf, "Baseline (long/flat)"),
            stats(pathA.reindex(idx).loc[sl], rf, "Path A (long/flat v2)"),
            stats(pathB.reindex(idx).loc[sl], rf, "Path B (long/short)"),
            stats(spy.loc[sl], rf, "SPY buy & hold"),
        ])

    mid = idx[len(idx) // 2]
    block("FULL PERIOD 2008-2026 (after costs)", slice(None))
    block("2nd HALF 2017-2026 (the hard regime)", slice(mid, None))
