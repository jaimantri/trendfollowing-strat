"""
Step 4 — THE BACKTEST ENGINE
============================

Run the whole machine over history: every month, read signals, size positions,
hold for the month, pay trading costs, and track the equity curve. Two honesty
mechanisms are baked in:

  * LOOK-AHEAD PROTECTION: weights decided at month-end t are applied only to
    returns AFTER t (a one-day shift). We never trade on a price we haven't
    "seen" yet.
  * TRANSACTION COSTS: each rebalance we charge COST_BPS on the turnover (how
    much the portfolio changed). Rotation systems trade a lot; ignoring this is
    the most common way a backtest flatters itself.
"""

import numpy as np
import pandas as pd

from data import download_prices, UNIVERSE, CASH_PROXY
from signals import trend_score_daily
from sizing import target_weights_on, VOL_WINDOW

COST_BPS = 5  # one-way trading cost in basis points (0.05%). Conservative for ETFs.


def last_trading_day_each_month(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Actual last TRADING day of each month (not the calendar 30th/31st).

    WHY: rebalancing on a calendar date that's a weekend/holiday would misalign
    with our real price series. Using the true last trading day keeps weights and
    returns on the same dates -> no silent off-by-one look-ahead.
    """
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last().values)


def run_backtest(prices: pd.DataFrame, cost_bps: float = COST_BPS,
                 lookbacks=None, vol_window=VOL_WINDOW, target_vol=0.10,
                 max_gross=1.0):
    """Return a dict with daily strategy returns, the equity curve, and weights.

    lookbacks/vol_window/target_vol/max_gross are exposed so the validation suite
    can perturb every knob and confirm the edge isn't an artifact of one setting.
    """
    assets = [c for c in prices.columns if c in UNIVERSE]
    daily_ret = prices[assets].pct_change()
    cash_ret = prices[CASH_PROXY].pct_change().fillna(0.0)  # return on parked cash
    scores = trend_score_daily(prices, lookbacks=lookbacks)

    rebal_dates = last_trading_day_each_month(daily_ret.index)
    # Skip the warm-up period: we need 12m of history for the longest lookback
    # plus the vol window. No signal before that -> don't trade.
    max_lb = max((lookbacks or {"_": 252}).values()) if lookbacks else 252
    warmup = max_lb + vol_window
    rebal_dates = rebal_dates[rebal_dates >= daily_ret.index[warmup]]

    # --- 1. Decide target weights at each month-end (using only past data) ---
    W = pd.DataFrame(0.0, index=rebal_dates, columns=assets)
    for date in rebal_dates:
        W.loc[date] = target_weights_on(date, scores.loc[date], daily_ret,
                                        vol_window=vol_window, target_vol=target_vol,
                                        max_gross=max_gross)

    # --- 2. Hold those weights through the FOLLOWING month ---
    # Forward-fill month-end weights to every day, then shift 1 day so a weight
    # set at the close of day t is only "live" from day t+1. THIS is the
    # look-ahead guard.
    daily_w = W.reindex(daily_ret.index).ffill().shift(1).fillna(0.0)

    # --- 3. Daily portfolio return ---
    # invested legs + whatever isn't invested earns the cash (BIL) return.
    invested = (daily_w * daily_ret).sum(axis=1)
    cash_weight = 1.0 - daily_w.sum(axis=1)
    gross = invested + cash_weight * cash_ret

    # --- 4. Transaction costs on rebalance days ---
    # Turnover = how much the weight vector changed since last month. Cost is
    # charged in the row where the new weights take effect.
    turnover = daily_w.diff().abs().sum(axis=1)
    costs = turnover * (cost_bps / 1e4)
    net = gross - costs

    net = net.loc[rebal_dates[0]:]  # start the curve when we actually trade
    equity = (1 + net).cumprod()

    return {
        "returns": net,
        "equity": equity,
        "weights": daily_w,
        "turnover": turnover.loc[net.index],
        "gross_returns": gross.loc[net.index],
    }


if __name__ == "__main__":
    prices = download_prices()
    bt = run_backtest(prices)

    eq = bt["equity"]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] - 1
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    avg_annual_turnover = bt["turnover"].sum() / yrs

    print("=== BACKTEST SANITY (Phase 1, unlevered) ===")
    print(f"Period            : {eq.index[0].date()} -> {eq.index[-1].date()} ({yrs:.1f} yrs)")
    print(f"Total return      : {total*100:6.1f}%")
    print(f"CAGR              : {cagr*100:6.2f}%")
    print(f"Final $1 ->        : ${eq.iloc[-1]:.2f}")
    print(f"Avg annual turnover: {avg_annual_turnover*100:.0f}%  (cost drag is real)")
    print(f"Cost drag/yr (est) : {avg_annual_turnover*(COST_BPS/1e4)*100:.2f}%")
