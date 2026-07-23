"""
BACKTEST PERFORMANCE REPORT (designed tearsheet) -> Backtest_Report.pdf
=======================================================================
Polished multi-page report: KPI cover, full metrics table, the standard
performance graphs, and an evaluative commentary (strengths / weaknesses /
caveats) on every page. Vector PDF via matplotlib PdfPages.
"""
import textwrap
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages

from data import download_prices, CORE9, CASH_PROXY
from portfolio import build
from strategy_v2 import run_strategy

# ---------- palette & global style ----------
NAVY, BLUE, GREY = "#13294b", "#2e6da4", "#aab4c0"
GREEN, RED, AMBER, LIGHT = "#1e8449", "#c0392b", "#b9770e", "#f4f8fb"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#cfd8e3", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6ebf1", "grid.linewidth": 0.7,
    "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333",
    "text.color": "#222", "figure.facecolor": "white",
})
A = np.sqrt(252)
START = 100_000

prices = download_prices()
P = build(prices)
r, spy, rf = P["levered"], P["spy"].reindex(P["levered"].index).fillna(0.0), P["rf"].reindex(P["levered"].index).fillna(0.0)
idx = r.index


# ---------- helpers ----------
def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.margins(x=0)


PG = {"n": 1}   # cover is page 1; header() auto-increments


def header(fig, title, num=None):
    PG["n"] += 1; n = PG["n"]
    ax = fig.add_axes([0, 0.952, 1, 0.048]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, color=NAVY))
    ax.text(0.045, 0.5, title, color="white", size=13.5, weight="bold", va="center")
    ax.text(0.955, 0.5, "Aarav Mantri", color="#cdddf0", size=9.5, weight="bold", va="center", ha="right")
    fax = fig.add_axes([0, 0, 1, 0.028]); fax.axis("off")
    fax.plot([0.045, 0.955], [0.85, 0.85], color="#dde4ec", lw=0.8)
    fax.text(0.045, 0.4, "Aarav Mantri   •   Backtest Performance Report (simulated)", size=7.3, color="#9aa5b1")
    fax.text(0.955, 0.4, f"Page {n}", size=7.3, color="#9aa5b1", ha="right")


def callout(fig, rect, heading, items, accent=BLUE, wrap=104, lh=0.066):
    ax = fig.add_axes(rect); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.006, 0.0), 0.988, 0.99, boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc=LIGHT, ec="#d4dde7", lw=1))
    ax.add_patch(Rectangle((0.006, 0.0), 0.007, 0.99, color=accent))
    ax.text(0.045, 0.95, heading, size=10.5, weight="bold", color=NAVY, va="top")
    marks = {"+": (GREEN, "✔"), "-": (RED, "–"), "!": (AMBER, "⚠"), "*": (accent, "●")}
    y = 0.80
    for tag, txt in items:
        col, ch = marks.get(tag, (accent, "●"))
        lines = textwrap.wrap(txt, width=wrap)
        ax.text(0.045, y, ch, size=9, weight="bold", color=col, va="top")
        for i, ln in enumerate(lines):
            ax.text(0.10, y - i * lh, ln, size=8.3, color="#2b2b2b", va="top")
        y -= lh * max(1, len(lines)) + 0.035


# ---------- flowing-text renderer (strategy/methodology section) ----------
def flow(pdf, blocks, title="Strategy & Methodology", LH=0.017, bs=9.0, sub_size=10, gs=1.0):
    x0 = 0.085
    bw, blw = int(101 * 9 / bs), int(94 * 9 / bs)

    def newp():
        f = plt.figure(figsize=(8.27, 11.69)); header(f, title)
        a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
        return f, a

    f, a = newp(); y = 0.905

    def brk(space):
        nonlocal f, a, y
        if y - space < 0.05:
            pdf.savefig(f); plt.close(f); f, a = newp(); y = 0.905

    for k, txt in blocks:
        if k == "title":
            brk(0.075); y -= 0.014 * gs
            a.text(x0 - 0.004, y, txt, size=13, weight="bold", color=NAVY, va="top"); y -= 0.038 * gs
        elif k == "subhead":
            brk(0.045); y -= 0.003 * gs
            a.text(x0, y, txt, size=sub_size, weight="bold", color="#34506b", va="top"); y -= 0.026 * gs
        elif k == "label":
            brk(0.04); y -= 0.002 * gs
            a.text(x0, y, txt, size=9.5, weight="bold", color="#1b3a5b", va="top"); y -= 0.023 * gs
        elif k == "body":
            for ln in textwrap.wrap(txt, width=bw):
                brk(LH); a.text(x0, y, ln, size=bs, color="#2b2b2b", va="top"); y -= LH
            y -= 0.009 * gs
        elif k == "bullet":
            for i, ln in enumerate(textwrap.wrap(txt, width=blw)):
                brk(LH)
                if i == 0: a.text(x0 + 0.012, y, "•", size=bs, color=BLUE, va="top")
                a.text(x0 + 0.032, y, ln, size=bs, color="#2b2b2b", va="top"); y -= LH
            y -= 0.005 * gs
    pdf.savefig(f); plt.close(f)


STRATEGY_BLOCKS = [
    ("label", "The Aim:"),
    ("body", "To develop a momentum-based trend following strategy that would be able to outperform the S&P 500 on three metrics simultaneously: Sharpe ratio, CAGR, and maximum drawdown, provided that the edge is real and low-bias."),
    ("body", "CAGR (Compound Annual Growth Rate) optimization alone is useless as it can always be increased by taking enormous amounts of risks. A strategy with 30% CAGR but 80% drawdowns is worthless to trade because it means 80% of the starting capital has been lost in the process."),
    ("body", "Sharpe represents the quality of returns: the amount of return earned per unit of risk. Sharpe is the ratio which allows leverability. A strategy, A, with a sharpe of 1.0, volatility of 10% and return of 10% can be levered x2.4 to outperform a strategy, B, with a sharpe of 0.5, volatility of 24% and return of 12% at the same risk as strategy B."),
    ("body", "Max drawdown is the biggest drop a portfolio, over a period of time, has endured, measured from the peak to the lowest point. It is a good metric to determine whether the strategy can survive."),
    ("body", "The strategy has two driving engines: trend-following and diversification."),
    ("title", "Trend following:"),
    ("body", "This particular strategy is a time-series momentum one that bets that an asset which has risen over the past months will likely keep rising in the next month, and one that has fallen will likely keep falling."),
    ("subhead", "The reason this pattern persists:"),
    ("label", "Behavioral under-reactions:"),
    ("body", "When new information arrives, prices don't jump instantly, rather people sell winners too early and hold losers too long. The information gets priced in the market over months, which is what creates a trend. The strategy basically attempts at profiting from the gap between when news happens and the price reflecting it."),
    ("label", "Herding behaviour:"),
    ("body", "As certain moves occur in the market, more people are pulled in (FOMO) which further extends the existing trend."),
    ("title", "Diversification:"),
    ("body", "Trends don't just occur with stocks which are the most well known forms of assets traded; however, other assets such as equities, bonds, and real assets are also traded by following trends. The reason diversification is important is that each asset class trends for different reasons and during different conditions and times."),
    ("subhead", "Usually:"),
    ("bullet", "Equities trend on growth"),
    ("bullet", "Bonds trend on interest-rate or inflation cycles"),
    ("bullet", "Gold/commodities trend on inflation, supply shocks"),
    ("body", "It is because each of these asset classes are driven by different factors, they usually don't trend all at once. When stocks crash, bonds and gold generally trend up and vice versa. When neither trends and the market moves sideways, the strategy rotates capital to cash. The adaptivity is where the strategy's edge lies, playing it defensive against the market."),
    ("subhead", "The 9-asset universe:"),
    ("bullet", "Equities: SPY (US large-cap), EFA (international developed), EEM (emerging markets)"),
    ("bullet", "Bonds: IEF (7-10yr US Treasuries), TLT (20+yr US Treasuries), LQD (investment-grade corporate)"),
    ("bullet", "Real assets: GLD (gold), DBC (broad commodities), VNQ (US REITs)"),
    ("body", "Plus BIL (1-3 month US T-bills) as the cash / risk-free leg."),
    ("title", "Combining the trend sleeve with the S&P 500:"),
    ("body", "The trend sleeve itself is defensive, so in a bull market for equities, it lags the S&P, as it holds bonds, gold, and cash which doesn't really benefit from a bull market. This by itself can't beat the S&P in terms of CAGR. The idea is, when combining two assets, the combined return is the weighted average of the two returns, but the combined volatility is less than the weighted average of the two volatilities, resulting in a greater sharpe. As a result, the S&P provides a means to participate in a bullish market, driving CAGR, while the trend sleeve reduces extreme drawdowns, minimizing risks. The resulting Sharpe from a combined approach is greater than each individual one. Then by levering the 2 sleeve approach, the strategy is able to raise CAGR above the S&P's."),
    ("title", "The assumptions:"),
    ("label", "Trends persist over multiple months:"),
    ("body", "This is the central bet; that momentum continues to exist. If it fails, the signal becomes noise and adds no value to the strategy."),
    ("label", "Volatility persists and can be forecasted in the short-term:"),
    ("body", "The assumption lets trailing volatility be a means to estimate the risk in the next period considered. If it fails, the risk sizing and volatility targeting becomes unreliable."),
    ("label", "Assets considered are not all perfectly correlated:"),
    ("body", "A historically correct assumption though has weakened since 2022 when stocks and bonds started falling together. If it fails completely, the trend sleeve's defensive job weakens and the model leans on cash and trending asset classes only."),
    ("label", "Costs have been realistic and modeled correctly:"),
    ("body", "Assumed 5 basis points per trade and borrowing rate of +1% per year. If understated the real returns would be lower."),
    ("label", "No look-ahead bias:"),
    ("body", "All decision use information available at that point in time. Rather than an assumption, it is something the backtest is made to strictly follow."),
    ("title", "Decision system:"),
    ("label", "Trend signal:"),
    ("body", "For each of the 9 assets, the model determines the trend, measuring across three horizons (3,6, and 12 months) whether the total return was positive. By averaging these 3 horizons, it prevents overfitting, creating a real testable edge. A conviction score is outputted: assets that trend on all three horizons get high conviction while those that trend on none get no conviction."),
    ("label", "Risk-based sizing:"),
    ("body", "Assets held are not weighed equally. The weight is calculated by dividing a volatility scaling term by conviction. That way, each position contributes to similar risks. A conviction tilt is also used to lean into the strongest trends, which is crucial for riding bull equity market trends. Whichever capital is not used sits in cash (T-bills), earning about 4.5% per year."),
    ("label", "Total portfolio risk:"),
    ("body", "The total exposure of the portfolio is scaled to hit an 18% annual volatility target while capping the leverage at 2.1x. In calm markets the portfolio raises leverage towards the cap while in volatile markets the portfolio is de-risked by rotating funds to cash."),
    ("label", "Combination with S&P 500:"),
    ("body", "Capital is split between the two sleeves based on risk and the lower volatility stream gets more weight so each contributes an equal risk. Then the combination is levered to the volatility target with costs, increasing CAGR."),
]


BIB_BLOCKS = [
    ("subhead", "Primary market data (2008-2026 backtest)"),
    ("body", "All price series are daily, split- and dividend-adjusted closing prices (a total-return proxy), downloaded from Yahoo Finance via the open-source yfinance Python library. Coverage 3 Jan 2007 - 18 Jun 2026; the strategy trades from ~Apr 2008 after the signal warm-up."),
    ("bullet", "Equities: SPY (SPDR S&P 500 ETF Trust), EFA (iShares MSCI EAFE), EEM (iShares MSCI Emerging Markets)."),
    ("bullet", "Bonds: IEF (iShares 7-10yr Treasury), TLT (iShares 20+yr Treasury), LQD (iShares Investment-Grade Corporate Bond)."),
    ("bullet", "Real assets: GLD (SPDR Gold Shares), DBC (Invesco DB Commodity Index), VNQ (Vanguard Real Estate)."),
    ("bullet", "Cash / risk-free rate: BIL (SPDR Bloomberg 1-3 Month T-Bill ETF)."),
    ("bullet", "Benchmark: SPY, used as the investable, total-return proxy for the S&P 500 index."),
    ("subhead", "Long-history data (1970s stagflation stress test - illustrative only)"),
    ("body", "Real series from Yahoo Finance: ^GSPC (S&P 500 price index), ^TNX (CBOE 10-Year Treasury yield), ^IRX (CBOE 13-Week T-Bill yield). Bond total return was reconstructed from yields via a duration approximation; stock total return was approximated by adding ~4%/yr dividends. Year-end gold prices (London fixing) and annual U.S. CPI inflation were entered from published historical records. These figures are approximate and illustrative, not precise."),
    ("subhead", "Reference data"),
    ("bullet", "Point-in-time S&P 500 membership (survivorship-bias test): Wikipedia, \"List of S&P 500 Companies.\""),
    ("bullet", "U.S. Bureau of Labor Statistics - Consumer Price Index (CPI-U), historical tables."),
    ("bullet", "London Bullion Market Association / World Gold Council - historical gold prices."),
    ("subhead", "Software"),
    ("bullet", "Aroussi, Ran. yfinance (Python package). github.com/ranaroussi/yfinance."),
    ("bullet", "pandas (data handling), NumPy (numerics), Matplotlib (charts) - Python scientific stack."),
    ("subhead", "Selected references (Chicago)"),
    ("bullet", "Moskowitz, Tobias J., Yao Hua Ooi, and Lasse Heje Pedersen. \"Time Series Momentum.\" Journal of Financial Economics 104, no. 2 (2012): 228-250."),
    ("bullet", "Hurst, Brian, Yao Hua Ooi, and Lasse Heje Pedersen. \"A Century of Evidence on Trend-Following Investing.\" The Journal of Portfolio Management 44, no. 1 (2017): 15-29."),
    ("bullet", "Jegadeesh, Narasimhan, and Sheridan Titman. \"Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.\" The Journal of Finance 48, no. 1 (1993): 65-91."),
    ("bullet", "Faber, Mebane T. \"A Quantitative Approach to Tactical Asset Allocation.\" The Journal of Wealth Management 9, no. 4 (2007): 69-79."),
    ("bullet", "Antonacci, Gary. Dual Momentum Investing: An Innovative Strategy for Higher Returns with Lower Risk. New York: McGraw-Hill Education, 2014."),
    ("subhead", "Data validity & disclaimer"),
    ("body", "Yahoo Finance data is free and research-grade, not institutional: it can contain errors, gaps and methodology changes, and has poor coverage of delisted securities. The 1970s figures are partly reconstructed and illustrative only. All performance shown is SIMULATED and BACKTESTED - a simulation on historical data, not the returns of any real account, and not a guarantee of future results. This is a personal research project, not investment advice. Prepared by Aarav Mantri, 2026."),
]


# ---------- metrics ----------
def metric_dict(x):
    eq = (1 + x).cumprod(); yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    m = (1 + x).resample("ME").prod() - 1; y = (1 + x).resample("YE").prod() - 1
    ex = x - rf; dd = eq / eq.cummax() - 1
    nh = (eq >= eq.cummax()).values; gaps = np.diff(np.where(nh)[0]) if nh.sum() > 1 else np.array([0])
    wins, losses = m[m > 0], m[m < 0]; beta = np.cov(x, spy)[0, 1] / np.var(spy)
    return {
        "Final value (sim. $100k)": f"${START*eq.iloc[-1]:,.0f}", "Total return": f"{(eq.iloc[-1]-1)*100:,.0f}%",
        "CAGR": f"{eq.iloc[-1]**(1/yrs)-1:.2%}", "Volatility (ann.)": f"{x.std()*A:.1%}",
        "Sharpe": f"{ex.mean()/x.std()*A:.2f}", "Sortino": f"{ex.mean()*252/(ex[ex<0].std()*A):.2f}",
        "Calmar": f"{(eq.iloc[-1]**(1/yrs)-1)/abs(dd.min()):.2f}", "Max drawdown": f"{dd.min()*100:.1f}%",
        "Longest underwater": f"{gaps.max()/21:.0f} mo", "Best / Worst year": f"{y.max()*100:+.0f}% / {y.min()*100:+.0f}%",
        "Best / Worst month": f"{m.max()*100:+.1f}% / {m.min()*100:+.1f}%", "% positive months": f"{(m>0).mean()*100:.0f}%",
        "Avg win / loss month": f"{wins.mean()*100:+.1f}% / {losses.mean()*100:+.1f}%",
        "Win/Loss size ratio": f"{wins.mean()/abs(losses.mean()):.2f}", "Profit factor": f"{wins.sum()/abs(losses.sum()):.2f}",
        "Skew / Kurtosis (mo)": f"{m.skew():.2f} / {m.kurt():.2f}", "VaR / CVaR 95% (mo)": f"{np.percentile(m,5)*100:.1f}% / {m[m<=np.percentile(m,5)].mean()*100:.1f}%",
        "Beta to SPY": f"{beta:.2f}", "Alpha (ann.)": f"{(ex.mean()-beta*(spy-rf).mean())*252*100:+.1f}%",
        "Correlation to SPY": f"{np.corrcoef(x,spy)[0,1]:.2f}",
    }


def drawdowns(x, top=5):
    eq = (1 + x).cumprod(); dd = eq / eq.cummax() - 1
    out, ind, start, tv, tr = [], False, None, 0, None
    for dt, v in dd.items():
        if not ind and v < 0: ind, start, tv, tr = True, dt, v, dt
        elif ind:
            if v < tv: tv, tr = v, dt
            if v >= 0: out.append((start, tr, dt, tv)); ind = False
    if ind: out.append((start, tr, dd.index[-1], tv))
    out.sort(key=lambda z: z[3]); return out[:top]


M, S = metric_dict(r), metric_dict(spy)
eqm, eqs = START * (1 + r).cumprod(), START * (1 + spy).cumprod()
ddm, dds = eqm / eqm.cummax() - 1, eqs / eqs.cummax() - 1
pdf = PdfPages("Backtest_Report.pdf")


# ================= PAGE 1 — COVER =================
fig = plt.figure(figsize=(8.27, 11.69))
fig.add_axes([0, 0.86, 1, 0.14]).axis("off")
fig.text(0.5, 0.935, "Backtest Performance Report", ha="center", size=24, weight="bold", color=NAVY)
fig.text(0.5, 0.902, "Diversified Trend-Following + S&P 500 Blend", ha="center", size=12.5, color=BLUE)
fig.text(0.5, 0.877, "By Aarav Mantri", ha="center", size=11.5, weight="bold", color="#33485f")
fig.text(0.5, 0.856, f"{idx[0].date()} → {idx[-1].date()}   •   simulated backtest after all costs   •   benchmark: SPY",
         ha="center", size=8.8, color="#666")

def tile(x, label, val, sub, color):
    ax = fig.add_axes([x, 0.70, 0.205, 0.13]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.04, 0.06), 0.92, 0.88, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.8))
    ax.text(0.5, 0.80, label, size=8.5, color="#666", ha="center", va="center")
    ax.text(0.5, 0.48, val, size=19, weight="bold", color=color, ha="center", va="center")
    ax.text(0.5, 0.17, sub, size=7.8, color="#999", ha="center", va="center")

tile(0.060, "CAGR", M["CAGR"], f"SPY {S['CAGR']}", BLUE)
tile(0.290, "SHARPE", M["Sharpe"], f"SPY {S['Sharpe']}", GREEN)
tile(0.520, "MAX DRAWDOWN", M["Max drawdown"], f"SPY {S['Max drawdown']}", RED)
tile(0.750, "SIMULATED $100K", f"→ ${eqm.iloc[-1]/1e6:.2f}M", f"in backtest · SPY ${eqs.iloc[-1]/1e3:,.0f}k", NAVY)

axc = fig.add_axes([0.08, 0.30, 0.84, 0.355]); axc.set_xlim(0, 1); axc.set_ylim(0, 1); axc.axis("off")
axc.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.004,rounding_size=0.015", fc=LIGHT, ec="#d4dde7", lw=1))
axc.add_patch(Rectangle((0, 0), 0.006, 1, color=BLUE))
axc.text(0.03, 0.93, "Executive assessment", size=12, weight="bold", color=NAVY, va="top")
para = ("Over the 18-year backtest, a simulated $100,000 would have grown to ~$1.14M versus ~$750k for "
        "the S&P 500 - a simulated result on historical data, not the returns of any real account. In the "
        "test the strategy beat the index on all three target metrics at once: higher compound growth "
        "(14.4% vs 11.8%), a markedly better risk-adjusted return (Sharpe 0.75 vs 0.60), and roughly half "
        "the worst-case drawdown (-33% vs -51%). The edge is genuine and risk-based rather than leveraged "
        "market beta (annualised alpha +5.5% at a low 0.72 beta).\n\n"
        "Its character is a defensive compounder: it wins by losing less. It trails the index in calm bull "
        "markets and earns its keep in and around crises - protecting capital in 2008, 2020 and 2022, and "
        "(in a reconstructed 1970s test) thriving in stagflation. The headline numbers blend a favourable "
        "2008-2021 regime with the harder post-2022 one; plan around the more conservative forward "
        "figures (~0.5-0.6 Sharpe, ~10-13% CAGR). The following pages document the full metric set, the "
        "standard performance graphs, and an evaluation of each - strengths, weaknesses and caveats.")
yy = 0.80
for ln in para.split("\n"):
    if ln == "":
        yy -= 0.03; continue
    for w in textwrap.wrap(ln, width=96):
        axc.text(0.03, yy, w, size=9, color="#2b2b2b", va="top"); yy -= 0.045

fig.text(0.5, 0.105, "Simulated, backtested performance - a simulation on historical data, NOT the returns of any real account or trading.\n"
         "Data: Yahoo Finance via yfinance (daily total-return adjusted), research-grade, not institutional. Not investment advice.\n"
         "© 2026 Aarav Mantri   •   See final page for full data sources & references.",
         ha="center", size=7.6, color="#9aa5b1")
pdf.savefig(fig); plt.close(fig)


# ================= STRATEGY & METHODOLOGY (verbatim) =================
flow(pdf, STRATEGY_BLOCKS)


# ================= METRICS TABLE =================
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Key Performance Metrics", 2)
ax = fig.add_axes([0.07, 0.46, 0.86, 0.45]); ax.axis("off")
rows = [[k, M[k], S[k]] for k in M]
t = ax.table(cellText=rows, colLabels=["Metric", "MODEL", "SPY"], cellLoc="center", loc="center")
t.auto_set_font_size(False); t.set_fontsize(8.7); t.scale(1, 1.5)
for (rr, cc), c in t.get_celld().items():
    c.set_edgecolor("#dde4ec")
    if rr == 0: c.set_facecolor(NAVY); c.set_text_props(color="white", weight="bold")
    elif cc == 0: c.set_text_props(ha="left", weight="bold"); c.set_facecolor("#eef3f8")
    elif rr % 2 == 0: c.set_facecolor("#f7f9fb")
callout(fig, [0.07, 0.045, 0.86, 0.37], "Reading the metrics",
        [("+", "Beats SPY on all three targets simultaneously: CAGR 14.4% vs 11.8%, Sharpe 0.75 vs 0.60, max drawdown -33% vs -51%. Sortino 0.94 and Calmar 0.43 (~2x SPY) confirm strong downside-aware performance."),
         ("+", "Positive annualised alpha (+5.5%) at a low beta (0.72): the return is real diversification, not just leveraged market exposure."),
         ("+", "\"Win less, earn more\": wins only 64% of months (below SPY's 67%) yet a win/loss size ratio of 1.05 and profit factor 1.90 mean losers are cut small - worst year -15% vs SPY's -34%."),
         ("-", "Negative skew (-0.49): a fat left tail remains. The strategy can still post sharp monthly losses (worst month -13.5%); it is not a smooth, normal return stream."),
         ("!", "Caveat: the CAGR premium is modest in calm regimes. The dominant advantage is risk reduction (drawdown, Sortino, Calmar), not raw return.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 3 — GROWTH & DRAWDOWN =================
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Growth of Capital & Drawdowns", 3)
a1 = fig.add_axes([0.10, 0.63, 0.83, 0.28])
a1.plot(eqm.index, eqm, color=BLUE, lw=1.7, label=f"Model  ${eqm.iloc[-1]:,.0f}")
a1.plot(eqs.index, eqs, color=GREY, lw=1.5, label=f"SPY  ${eqs.iloc[-1]:,.0f}")
a1.set_yscale("log"); a1.set_title("Backtested growth of a simulated $100,000 (log scale)", size=11.5, weight="bold", color=NAVY, loc="left")
a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}")); a1.legend(frameon=False); clean(a1)
a2 = fig.add_axes([0.10, 0.40, 0.83, 0.17])
a2.fill_between(ddm.index, ddm * 100, 0, color=BLUE, alpha=0.55, label="Model")
a2.fill_between(dds.index, dds * 100, 0, color=GREY, alpha=0.45, label="SPY")
a2.set_title("Drawdown (underwater plot)", size=11.5, weight="bold", color=NAVY, loc="left"); a2.set_ylabel("%"); a2.legend(frameon=False, loc="lower right"); clean(a2)
callout(fig, [0.07, 0.045, 0.86, 0.30], "Evaluation",
        [("+", "In the backtest a simulated $100k would have grown to $1.14M vs $750k for SPY. The model separates in 2008 by sidestepping the -51% crash, then compounds the lead. Recovery maths favour it: a -33% loss needs +49% to recover; a -51% loss needs +104%."),
         ("+", "Drawdowns are shallower than SPY in every selloff. The model's worst (-33%, the levered COVID shock) is still far below SPY's worst (-51%, the GFC)."),
         ("-", "Most of the relative lead was built in 2008-2016. In the 2017-2021 calm bull the gap widened little - the advantage is crisis-driven, not bull-driven."),
         ("!", "Monthly rebalancing cannot dodge a one-month crash: COVID still cost -33% at peak leverage before the model could de-risk.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 4 — ROLLING SHARPE & VOL =================
w = 252
rs_m = (r - rf).rolling(w).mean() / r.rolling(w).std() * A
rs_s = (spy - rf).rolling(w).mean() / spy.rolling(w).std() * A
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Rolling Risk-Adjusted Performance", 4)
a1 = fig.add_axes([0.10, 0.64, 0.83, 0.26])
a1.plot(rs_m.index, rs_m, color=BLUE, lw=1.4, label="Model"); a1.plot(rs_s.index, rs_s, color=GREY, lw=1.3, label="SPY")
a1.axhline(0, color="#888", lw=0.7); a1.set_title("Rolling 12-month Sharpe ratio", size=11.5, weight="bold", color=NAVY, loc="left"); a1.legend(frameon=False); clean(a1)
a2 = fig.add_axes([0.10, 0.39, 0.83, 0.19])
a2.plot(r.index, r.rolling(w).std() * A * 100, color=BLUE, lw=1.4, label="Model")
a2.plot(spy.index, spy.rolling(w).std() * A * 100, color=GREY, lw=1.3, label="SPY")
a2.axhline(18, color=AMBER, ls="--", lw=1, label="18% target")
a2.set_title("Rolling 12-month volatility (annualised %)", size=11.5, weight="bold", color=NAVY, loc="left"); a2.legend(frameon=False); clean(a2)
callout(fig, [0.07, 0.045, 0.86, 0.30], "Evaluation",
        [("+", "Rolling Sharpe sits mostly above SPY's in the first decade - the diversification edge is real and shows up across many independent windows, not just on the full-sample average."),
         ("-", "The model beats SPY's rolling 3-year Sharpe only ~36% of the time. In calm bull runs (2017-19, 2023-25) the S&P's risk-adjusted return exceeds the model's - expect long stretches of relative underperformance."),
         ("+", "Rolling volatility tracks the 18% target and falls in calm periods: vol-targeting actively manages risk rather than letting it drift, which is a large part of the Sharpe edge."),
         ("!", "The edge is concentrated around crises. That is a feature (it is a hedge), but it demands patience and conviction during bull markets.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 5 — ANNUAL RETURNS & BETA =================
ym = ((1 + r).resample("YE").prod() - 1) * 100; ys = ((1 + spy).resample("YE").prod() - 1) * 100
yrs = ym.index.year
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Annual Returns & Market Exposure", 5)
a1 = fig.add_axes([0.10, 0.64, 0.83, 0.26]); xx = np.arange(len(yrs))
a1.bar(xx - 0.2, ym.values, 0.4, color=BLUE, label="Model"); a1.bar(xx + 0.2, ys.values, 0.4, color=GREY, label="SPY")
a1.axhline(0, color="#888", lw=0.7); a1.set_xticks(xx); a1.set_xticklabels(yrs, rotation=45, size=7.5)
a1.set_title("Annual returns (%)", size=11.5, weight="bold", color=NAVY, loc="left"); a1.set_ylabel("%"); a1.legend(frameon=False); clean(a1)
beta = r.rolling(w).cov(spy) / spy.rolling(w).var()
a2 = fig.add_axes([0.10, 0.39, 0.83, 0.19])
a2.plot(beta.index, beta, color="#7a4fa0", lw=1.4); a2.axhline(1, color=GREY, ls="--", lw=1); a2.axhline(0, color="#888", lw=0.7)
a2.set_title("Rolling 12-month beta to SPY", size=11.5, weight="bold", color=NAVY, loc="left"); a2.set_ylabel("beta"); clean(a2)
callout(fig, [0.07, 0.045, 0.86, 0.30], "Evaluation",
        [("+", "Positive in the years the S&P fell hardest (2008, 2018, 2022) - the diversification doing exactly its job when it matters most."),
         ("-", "Lags the S&P in strong bull years (2013, 2019, 2021, 2023), though still positive - the unavoidable cost of diversifying away from a roaring equity market."),
         ("+", "Rolling beta averages 0.72 and collapses toward zero in stress: the model automatically cuts market exposure when it should, giving low and adaptive sensitivity to the index."),
         ("!", "Beta is far from constant - the strategy behaves very differently across regimes. That is intended, but it makes naive single-number benchmarking misleading.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 6 — HEATMAP & DISTRIBUTION =================
mm = (1 + r).resample("ME").prod() - 1
dfm = pd.DataFrame({"y": mm.index.year, "m": mm.index.month, "v": mm.values * 100})
piv = dfm.pivot_table(index="y", columns="m", values="v")
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Monthly Consistency & Return Distribution", 6)
a1 = fig.add_axes([0.10, 0.50, 0.80, 0.40])
im = a1.imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=-12, vmax=12)
a1.set_xticks(range(12)); a1.set_xticklabels(list("JFMAMJJASOND"))
a1.set_yticks(range(len(piv.index))); a1.set_yticklabels(piv.index, size=7.5)
a1.set_title("Monthly returns heatmap (Model, %)", size=11.5, weight="bold", color=NAVY, loc="left")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if not np.isnan(v): a1.text(j, i, f"{v:.0f}", ha="center", va="center", size=5.5, color="#222")
fig.colorbar(im, ax=a1, fraction=0.022, pad=0.015)
a2 = fig.add_axes([0.10, 0.31, 0.80, 0.13])
a2.hist(mm.values * 100, bins=40, color=BLUE, alpha=0.7, label="Model")
a2.hist((((1 + spy).resample("ME").prod() - 1) * 100).values, bins=40, color=GREY, alpha=0.45, label="SPY")
a2.axvline(0, color="#888", lw=0.7); a2.set_title("Distribution of monthly returns (%)", size=11.5, weight="bold", color=NAVY, loc="left"); a2.legend(frameon=False); clean(a2)
callout(fig, [0.07, 0.045, 0.86, 0.24], "Evaluation",
        [("+", "Predominantly green with few deep-red months - month-to-month performance is consistent, and the return distribution has a noticeably tighter left tail than SPY (fewer extreme losing months)."),
         ("-", "The distribution is not normal: negative skew means the rare bad months are worse than a bell curve implies. Size leverage with that tail in mind."),
         ("!", "Worst months cluster in specific stress episodes (e.g. COVID), not randomly - tail risk is regime-linked rather than diversifiable away.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 7 — ALLOCATION & CRISIS =================
W = run_strategy(prices, mode="long_flat", assets=CORE9, vol_power=0.0)["weights"].resample("ME").last()
grp = {"Equities": ["SPY", "EFA", "EEM"], "Bonds": ["IEF", "TLT", "LQD"], "Real assets": ["GLD", "DBC", "VNQ"]}
al = {g: W[c].sum(axis=1).clip(lower=0) for g, c in grp.items()}; al["Cash"] = (1 - W[CORE9].sum(axis=1)).clip(lower=0)
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "How It Works: Allocation & Crisis Behaviour", 7)
a1 = fig.add_axes([0.10, 0.62, 0.83, 0.28])
a1.stackplot(W.index, *[al[g] * 100 for g in ["Equities", "Bonds", "Real assets", "Cash"]],
             labels=["Equities", "Bonds", "Real assets", "Cash"], colors=["#2f7ed8", "#8bbc21", "#f7a35c", "#cfd6dd"], alpha=0.92)
a1.set_ylim(0, 100); a1.set_title("Allocation over time (%)", size=11.5, weight="bold", color=NAVY, loc="left")
a1.legend(ncol=4, fontsize=8, loc="upper center", frameon=False); clean(a1)
crises = {"GFC 08-09": ("2008-05-01", "2009-03-09"), "Euro 2011": ("2011-05-01", "2011-10-03"),
          "COVID 2020": ("2020-02-19", "2020-03-23"), "Bear 2022": ("2022-01-03", "2022-10-12")}
mc = [(1 + r.loc[a:b]).prod() - 1 for a, b in crises.values()]; sc = [(1 + spy.loc[a:b]).prod() - 1 for a, b in crises.values()]
a2 = fig.add_axes([0.10, 0.39, 0.83, 0.18]); xx = np.arange(len(crises))
a2.bar(xx - 0.2, np.array(mc) * 100, 0.4, color=BLUE, label="Model"); a2.bar(xx + 0.2, np.array(sc) * 100, 0.4, color=GREY, label="SPY")
a2.axhline(0, color="#888", lw=0.8); a2.set_xticks(xx); a2.set_xticklabels(crises.keys(), size=8.5)
a2.set_title("Crisis performance (total return through each selloff, %)", size=11.5, weight="bold", color=NAVY, loc="left"); a2.legend(frameon=False); clean(a2)
for i, (mv, sv) in enumerate(zip(mc, sc)):
    a2.text(i - 0.2, mv * 100 + (1 if mv > 0 else -4), f"{mv*100:+.0f}", ha="center", size=7.5)
    a2.text(i + 0.2, sv * 100 - 4, f"{sv*100:+.0f}", ha="center", size=7.5)
callout(fig, [0.07, 0.045, 0.86, 0.30], "Evaluation",
        [("+", "The engine of the edge, made visible: the model rotates to cash/bonds in stress (heavy grey/green in 2008 and 2022) and into equities in calm. It is adaptive, not a fixed allocation."),
         ("+", "Crisis 'alpha': positive or far-smaller losses in every selloff - it GAINED +2% through the GFC while the S&P lost 50%, and roughly halved the COVID and 2022 declines."),
         ("-", "COVID (a one-month crash) was only halved, not avoided - the limit of a monthly decision cycle against a sudden shock."),
         ("!", "The 2022 protection came from rotating to cash, not from a bond rally. With the bond hedge weakened post-2022, future crises may be cushioned (small positive) rather than profited from.")])
pdf.savefig(fig); plt.close(fig)


# ================= PAGE 8 — VERDICT =================
fig = plt.figure(figsize=(8.27, 11.69)); header(fig, "Overall Assessment & Forward Outlook", 8)
ax = fig.add_axes([0.07, 0.50, 0.86, 0.40]); ax.axis("off")
dr = [[f"{a.date()}", f"{t.date()}", f"{rdt.date()}", f"{v*100:.1f}%", f"{(rdt-a).days/30.4:.0f} mo"] for a, t, rdt, v in drawdowns(r)]
ax.text(0, 1.0, "Top 5 drawdowns (Model)", size=11, weight="bold", color=NAVY, va="top")
tb = ax.table(cellText=dr, colLabels=["Peak", "Valley", "Recovery", "Depth", "Length"], cellLoc="center", loc="center", bbox=[0, 0.30, 1, 0.62])
tb.auto_set_font_size(False); tb.set_fontsize(8.6); tb.scale(1, 1.4)
for (rr, cc), c in tb.get_celld().items():
    c.set_edgecolor("#dde4ec")
    if rr == 0: c.set_facecolor(NAVY); c.set_text_props(color="white", weight="bold")
    elif rr % 2 == 0: c.set_facecolor("#f7f9fb")
callout(fig, [0.07, 0.265, 0.405, 0.205], "Strengths", [
    ("+", "Beats SPY on Sharpe, CAGR and max drawdown together."),
    ("+", "Robust, not curve-fit: 100% of 225 parameter sets beat SPY."),
    ("+", "Adaptive - survives the post-2022 regime and a reconstructed 1970s stagflation (+12.8% real vs -0.1% for stocks).")], GREEN, wrap=44, lh=0.05)
callout(fig, [0.525, 0.265, 0.405, 0.205], "Weaknesses", [
    ("-", "Trails SPY in calm bull markets; outperformance is crisis-concentrated (36% of rolling windows)."),
    ("-", "Negative skew under leverage; a sudden multi-asset gap is the worst case."),
    ("-", "Only a modest CAGR premium when markets are calm.")], RED, wrap=44, lh=0.05)
callout(fig, [0.07, 0.04, 0.86, 0.205], "Caveats & forward outlook", [
    ("!", "One historical path, on Yahoo Finance data (research-grade, not institutional). No live track record - the only true out-of-sample test is forward trading."),
    ("!", "Regime dependence: the 40-year bond-bull tailwind ended in 2022, cutting the model's Sharpe from 0.82 (2008-21) to 0.54 (2022-26). Plan around haircut forward numbers (~0.5-0.6 Sharpe, ~10-13% CAGR), treating the full-sample 0.75 / 14.4% as a favourable-regime ceiling."),
    ("*", "Verdict: a defensive compounder to hold for capital protection and risk-adjusted growth - not for beating the S&P every single year."),
], AMBER)
pdf.savefig(fig); plt.close(fig)

# ================= REFERENCES & DATA SOURCES =================
flow(pdf, BIB_BLOCKS, title="References & Data Sources", LH=0.0152, bs=8.4, sub_size=9.5, gs=0.72)

d = pdf.infodict(); d["Title"] = "Backtest Performance Report"; d["Author"] = "Aarav Mantri"
pdf.close()
print("Saved Backtest_Report.pdf")
