"""
POINT-IN-TIME stock universe via Wikipedia — reduce survivorship bias.

Reconstruct S&P 500 membership as of a past CUTOFF date from Wikipedia's change
log, then compare a stock-trend sleeve run on:
  (A) CURRENT members  -> survivorship-biased (they all survived to today)
  (B) POINT-IN-TIME members at CUTOFF -> includes names later dropped/dead
The A-vs-B gap estimates the selection-bias portion. We also report how many
PIT tickers have NO free price data (the residual data-bias we can't fix here).
"""

import numpy as np
import pandas as pd

from data import download_prices, CASH_PROXY
from strategy_v2 import run_strategy
from metrics import stats

CUTOFF = pd.Timestamp("2010-01-01")
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def get_membership():
    import requests, io
    html = requests.get(WIKI, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    current = tables[0]
    cur_tickers = set(current["Symbol"].astype(str).str.replace(".", "-", regex=False))

    changes = tables[1]
    changes.columns = ["_".join(map(str, c)).strip() if isinstance(c, tuple) else c
                       for c in changes.columns]
    # locate date / added / removed columns robustly
    date_col = [c for c in changes.columns if "Date" in c][0]
    add_col = [c for c in changes.columns if "Added" in c and "Ticker" in c][0]
    rem_col = [c for c in changes.columns if "Removed" in c and "Ticker" in c][0]
    changes[date_col] = pd.to_datetime(changes[date_col], errors="coerce")

    # reconstruct membership at CUTOFF: undo every change AFTER cutoff
    members = set(cur_tickers)
    post = changes[changes[date_col] > CUTOFF].sort_values(date_col, ascending=False)
    for _, r in post.iterrows():
        a = str(r[add_col]).replace(".", "-"); rm = str(r[rem_col]).replace(".", "-")
        if a and a != "nan":
            members.discard(a)        # added after cutoff -> not a member at cutoff
        if rm and rm != "nan":
            members.add(rm)           # removed after cutoff -> WAS a member at cutoff
    return sorted(cur_tickers), sorted(members)


def fetch(tickers):
    import os, yfinance as yf
    cache = "stocks_pit_cache.csv"
    if os.path.exists(cache):
        px = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        px = yf.download(tickers, start="2007-01-01", auto_adjust=True, progress=False)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame()
        px.to_csv(cache)
    have = [t for t in tickers if t in px.columns and px[t].notna().sum() > 250]
    return px, have


if __name__ == "__main__":
    base = download_prices()
    rf = base[CASH_PROXY].pct_change().fillna(0.0)

    current, pit = get_membership()
    dead = sorted(set(pit) - set(current))
    print(f"Current S&P 500 members:        {len(current)}")
    print(f"Reconstructed members @ {CUTOFF.date()}: {len(pit)}")
    print(f"  ...of which now GONE (dropped/dead): {len(dead)}  <- the survivorship names")

    union = sorted(set(current) | set(pit))
    print(f"\nDownloading {len(union)} tickers (incl. delisted)...")
    px, have = fetch(union)
    have_cur = [t for t in current if t in have]
    have_pit = [t for t in pit if t in have]
    dead_have = [t for t in dead if t in have]
    print(f"  current members with usable data : {len(have_cur)}/{len(current)}")
    print(f"  PIT members with usable data     : {len(have_pit)}/{len(pit)}")
    print(f"  DEAD names with usable data      : {len(dead_have)}/{len(dead)}  "
          f"<- if low, free data still hides the bias")

    merged = base[[CASH_PROXY, "SPY"]].join(px, how="left")

    def sleeve(assets, label, clip):
        r = run_strategy(merged, mode="long_flat", assets=assets, vol_power=0.0,
                         clip_daily=clip)["returns"]
        st = stats(r, rf, label)
        print(f"  {label:<36}{st['CAGR']*100:7.1f}%  Sharpe {st['Sharpe']:5.2f}  "
              f"MaxDD {st['MaxDD']*100:.1f}%")

    print("\n=== RAW (uncleaned) — note the corrupt PIT number ===")
    sleeve(have_cur, "(A) CURRENT members", None)
    sleeve(have_pit, "(B) POINT-IN-TIME @2010", None)

    print("\n=== CLEANED (daily returns winsorized at +/-50% to kill data errors) ===")
    sleeve(have_cur, "(A) CURRENT members (biased)", 0.50)
    sleeve(have_pit, "(B) POINT-IN-TIME @2010 (fairer)", 0.50)
    print("\nGap A-minus-B (cleaned) = survivorship bias removed. Still imperfect:")
    print(f"only {len(dead_have)}/{len(dead)} dead names have free data, and it's dirty.")
