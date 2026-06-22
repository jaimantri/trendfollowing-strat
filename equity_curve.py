"""Equity curve + drawdown for the locked model vs SPY, $100k start."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import download_prices, CASH_PROXY
from portfolio import build

START = 100_000

prices = download_prices()
P = build(prices)
r, spy = P["levered"], P["spy"]
eq_m = START * (1 + r).cumprod()
eq_s = START * (1 + spy).cumprod()
dd_m = eq_m / eq_m.cummax() - 1
dd_s = eq_s / eq_s.cummax() - 1

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})

ax1.plot(eq_m.index, eq_m, label=f"Model  (${eq_m.iloc[-1]:,.0f})", color="#1f77b4", lw=1.8)
ax1.plot(eq_s.index, eq_s, label=f"SPY    (${eq_s.iloc[-1]:,.0f})", color="#999999", lw=1.4)
ax1.set_yscale("log")
ax1.set_ylabel("Portfolio value (log scale)")
ax1.set_title("Trend+SPY Blend vs SPY — $100,000 invested (2008-2026, after costs)")
ax1.legend(loc="upper left", fontsize=11)
ax1.grid(True, which="both", alpha=0.25)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

ax2.fill_between(dd_m.index, dd_m * 100, 0, color="#1f77b4", alpha=0.6, label="Model")
ax2.fill_between(dd_s.index, dd_s * 100, 0, color="#999999", alpha=0.4, label="SPY")
ax2.set_ylabel("Drawdown %")
ax2.legend(loc="lower left", fontsize=10)
ax2.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("equity_curve.png", dpi=110)
print("Saved equity_curve.png")
print(f"Model: ${eq_m.iloc[-1]:,.0f}  (max DD {dd_m.min()*100:.0f}%)")
print(f"SPY:   ${eq_s.iloc[-1]:,.0f}  (max DD {dd_s.min()*100:.0f}%)")
