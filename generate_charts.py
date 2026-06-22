"""Generate the charts used in the write-up: allocation-over-time and crisis bars."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from strategy_v2 import run_strategy

prices = download_prices()
rf = prices[CASH_PROXY].pct_change().fillna(0.0)

# ---------- 1. Allocation over time (the adaptive rotation) ----------
W = run_strategy(prices, mode="long_flat", assets=CORE9, vol_power=0.0)["weights"]
Wm = W.resample("ME").last()
groups = {"Equities": ["SPY", "EFA", "EEM"], "Bonds": ["IEF", "TLT", "LQD"],
          "Real assets": ["GLD", "DBC", "VNQ"]}
alloc = {g: Wm[cols].sum(axis=1) for g, cols in groups.items()}
alloc["Cash"] = 1 - Wm[CORE9].sum(axis=1)
alloc = {k: v.clip(lower=0) for k, v in alloc.items()}

fig, ax = plt.subplots(figsize=(12, 5))
ax.stackplot(Wm.index, *[alloc[g] * 100 for g in ["Equities", "Bonds", "Real assets", "Cash"]],
             labels=["Equities", "Bonds", "Real assets", "Cash"],
             colors=["#2f7ed8", "#8bbc21", "#f7a35c", "#cccccc"], alpha=0.9)
ax.set_ylim(0, 100); ax.set_ylabel("Allocation %")
ax.set_title("How the model allocates over time — it rotates to cash/bonds in stress, equities in calm")
ax.legend(loc="upper center", ncol=4, fontsize=10)
ax.margins(x=0)
plt.tight_layout(); plt.savefig("allocation_chart.png", dpi=110)
print("Saved allocation_chart.png")

# ---------- 2. Crisis performance bars ----------
model = build(prices, assets=CORE9)["levered"]
spy = prices["SPY"].pct_change().reindex(model.index).fillna(0.0)
crises = {"GFC\n2008-09": ("2008-05-01", "2009-03-09"),
          "Euro\n2011": ("2011-05-01", "2011-10-03"),
          "COVID\n2020": ("2020-02-19", "2020-03-23"),
          "Bear\n2022": ("2022-01-03", "2022-10-12")}
m = [(1 + model.loc[a:b]).prod() - 1 for a, b in crises.values()]
s = [(1 + spy.loc[a:b]).prod() - 1 for a, b in crises.values()]
x = np.arange(len(crises)); w = 0.38
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w/2, np.array(m)*100, w, label="Model", color="#2f7ed8")
ax.bar(x + w/2, np.array(s)*100, w, label="SPY", color="#cccccc")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(crises.keys())
ax.set_ylabel("Total return through the selloff %")
ax.set_title("Crisis performance — the model protects (or profits) when SPY crashes")
ax.legend()
for i, (mv, sv) in enumerate(zip(m, s)):
    ax.text(i - w/2, mv*100 + (1 if mv > 0 else -3), f"{mv*100:+.0f}%", ha="center", fontsize=9)
    ax.text(i + w/2, sv*100 - 3, f"{sv*100:+.0f}%", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig("crisis_chart.png", dpi=110)
print("Saved crisis_chart.png")
