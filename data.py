"""
Step 1 — DATA LAYER
===================

Goal of this module: get clean, survivorship-safe-ish daily price history for a
DIVERSIFIED, multi-asset-class universe and cache it locally so we never hammer
the data provider twice.

WHY a multi-asset-class universe (and not just stocks)?
-------------------------------------------------------
Trend-following's edge does NOT come from being clever on one market. It comes
from running the SAME simple rule across many markets that don't move together.
- When stocks trend up, we ride stocks.
- When stocks crash, capital flows to bonds and gold, which then trend up — and
  our same rule rides THOSE instead. That rotation is the "crisis alpha" that
  gives trend its low max-drawdown vs the S&P.
So the universe is deliberately split across 3 macro buckets:
  EQUITIES  -> growth / risk-on
  BONDS     -> safety / rates
  REAL      -> inflation / commodities / real estate
Each bucket trends for different reasons, so they rarely all lose at once.

WHY ETFs?
---------
They're directly tradeable (you can actually buy them), have dividends baked in
via adjusted prices (so returns are honest), and have free clean data.
Downside: most only start ~2003-2007, so our backtest history is limited. We
accept that for now; it's the price of using instruments you can really trade.
"""

import os
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# The universe. Grouped so we can reason about diversification later.
# ---------------------------------------------------------------------------
UNIVERSE = {
    # Equities (risk-on growth)
    "SPY": "US large-cap equity",
    "QQQ": "US tech / Nasdaq-100 (innovation)",
    "IWM": "US small-cap equity",
    "EFA": "Intl developed equity",
    "EEM": "Emerging-market equity",
    # Bonds (safety / rates / credit)
    "IEF": "US 7-10y Treasuries",
    "TLT": "US 20y+ Treasuries",
    "LQD": "US investment-grade corp bonds",
    "HYG": "US high-yield credit",
    "TIP": "US TIPS (inflation-protected)",
    # Real assets (inflation / commodities / property)
    "GLD": "Gold",
    "SLV": "Silver",
    "DBC": "Broad commodities",
    "VNQ": "US REITs (real estate)",
    # Single commodities — genuinely uncorrelated trending markets (test)
    "USO": "Crude oil",
    "UNG": "Natural gas",
    "DBA": "Agriculture",
    "DBB": "Base metals (copper-heavy)",
}

# The original 9-asset universe — kept so experiments can compare old vs expanded
# on an apples-to-apples basis.
CORE9 = ["SPY", "EFA", "EEM", "IEF", "TLT", "LQD", "GLD", "DBC", "VNQ"]

# Cash proxy: short T-bills. This is BOTH where we park money when nothing is
# trending up AND our risk-free-rate proxy for computing Sharpe later.
CASH_PROXY = "BIL"

ALL_TICKERS = list(UNIVERSE.keys()) + [CASH_PROXY]

CACHE_FILE = os.path.join(os.path.dirname(__file__), "prices.csv")


def download_prices(start="2007-01-01", end=None, force=False) -> pd.DataFrame:
    """Download daily ADJUSTED close prices for the whole universe and cache them.

    WHY adjusted close? It folds dividends and splits back into the price, so a
    price series' % change equals the TOTAL return you'd actually earn. Using raw
    close would silently ignore dividends — fatal for bonds/REITs that pay a lot.

    WHY cache to disk? Backtesting is iterative — you'll re-run the strategy
    hundreds of times. Re-downloading each time is slow and rate-limited. We pull
    once, save to CSV, and load from disk after that.
    """
    if os.path.exists(CACHE_FILE) and not force:
        print(f"Loading cached prices from {CACHE_FILE}")
        return pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True)

    print(f"Downloading {len(ALL_TICKERS)} tickers from yfinance...")
    raw = yf.download(
        ALL_TICKERS,
        start=start,
        end=end,
        auto_adjust=True,   # <-- gives us total-return-adjusted prices
        progress=False,
    )

    # yfinance returns a multi-level column frame; we want just the 'Close'
    # (which is already adjusted because auto_adjust=True).
    prices = raw["Close"].copy()

    # Keep a stable column order matching our universe definition.
    prices = prices[[c for c in ALL_TICKERS if c in prices.columns]]

    prices.to_csv(CACHE_FILE)
    print(f"Saved {prices.shape[0]} rows x {prices.shape[1]} cols to {CACHE_FILE}")
    return prices


def summarize(prices: pd.DataFrame) -> None:
    """Quick sanity-check print so we TRUST the data before building on it.

    A backtest built on bad data is worse than useless — it looks fine and lies.
    So before anything else we check: when does each series start, how much data
    is missing, and do the price levels look sane?
    """
    print("\n=== DATA SANITY CHECK ===")
    print(f"Date range: {prices.index.min().date()} -> {prices.index.max().date()}")
    print(f"Rows (trading days): {len(prices)}")
    print("\nPer-ticker first valid date and missing-day count:")
    for col in prices.columns:
        s = prices[col]
        first = s.first_valid_index()
        n_missing = s.loc[first:].isna().sum() if first is not None else len(s)
        label = UNIVERSE.get(col, "cash proxy")
        print(f"  {col:5s} start={str(first.date()) if first is not None else 'NONE':12s} "
              f"missing_after_start={int(n_missing):4d}  ({label})")


if __name__ == "__main__":
    prices = download_prices(force=True)
    summarize(prices)
