# A Diversified Trend-Following Strategy
### Design, Mathematics, Results, and Forward Outlook — Full Write-up

---

## 1. Executive summary

This document describes a systematic, rules-based trading strategy that blends a
**diversified trend-following ("managed futures"-style) sleeve** with the S&P 500,
sizes positions by risk, and applies a survival-capped layer of leverage.

Over the 18-year backtest (2008–2026, after all trading and financing costs), a
**$100,000 investment grew to ~$1,142,000 — versus ~$750,000 for buy-and-hold
SPY** — while cutting the worst drawdown roughly in half.

| Metric | **Model** | SPY |
|---|---|---|
| $100k → | **$1,142,000** | $750,000 |
| CAGR | **14.4%** | 11.8% |
| Sharpe | **0.75** | 0.60 |
| Sortino | **0.94** | 0.72 |
| Max drawdown | **−33%** | −51% |
| Calmar | **0.43** | 0.23 |
| Worst year | **−15%** | −34% |
| Profit factor | **1.90** | 1.79 |

![Equity curve](equity_curve.png)

*The model (blue) pulls ahead in 2008 by not crashing, and compounds the lead.
Lower panel: drawdowns are shallower in every selloff.*

---

## 2. The aim

The goal was **not** to maximise raw return. It was to build a strategy with a
**real, low-overfitting edge** that beats the S&P 500 on the three metrics that
actually matter for long-term wealth:

1. **Sharpe ratio** — return per unit of risk (the quantity you can safely lever),
2. **CAGR** — compound growth,
3. **Maximum drawdown** — the worst peak-to-trough loss (the thing that ends
   strategies and tests investor nerve).

The guiding principle throughout: **optimise risk-adjusted return (Sharpe) first,
then apply leverage to reach a return target** — because leverage multiplies a
*good* Sharpe into a good CAGR, but multiplies a *fragile* one into ruin.

---

## 3. Core thesis — why trend-following, and why it works

**Trend-following** bets that an asset which has risen over the past several months
is more likely than chance to keep rising over the next month (and vice-versa).
This is one of the most robust empirical phenomena in finance, documented across
**100+ years and nearly every asset class**. It persists for structural,
behavioural reasons — not because markets are "dumb":

- **Under-reaction:** news and changes in fundamentals diffuse slowly; investors
  anchor to old prices and adjust too gradually, so information gets priced in
  over months rather than instantly — creating trends.
- **Flows & risk management:** large institutions rebalance with lags; persistent
  fund flows push prices the same direction for extended periods.
- **Herding:** as a move extends, momentum traders and stop-losses force more
  participants in (or out), feeding the trend.

Crucially, trend-following has **positive convexity / "crisis alpha"**: sustained
market crashes *are* downtrends, so a trend system steps aside (or profits) exactly
when buy-and-hold suffers most. This is why it cuts drawdowns.

**Why blend it with the S&P 500?** The trend sleeve alone is *defensive* — it
trails a roaring bull market because it diversifies away from stocks. But it is
only **+0.28 correlated** to the S&P. Combining two weakly-correlated return
streams produces a portfolio with a **higher Sharpe than either component alone** —
the one genuine "free lunch" in finance (diversification). The S&P provides
bull-market participation; the trend sleeve deletes the catastrophic drawdowns.

---

## 4. Assumptions

The strategy rests on a small number of explicit assumptions:

1. **Trends persist** on a multi-month horizon (the momentum premium continues to
   exist). 100+ years of evidence supports this, but it is the central bet.
2. **Volatility is persistent and forecastable** in the short term (turbulent
   periods cluster), so trailing volatility is a useful risk estimate.
3. **Diversification works** — i.e. the assets are not all perfectly correlated,
   so risk can be spread. (This weakened post-2022; see §10.)
4. **Costs are realistic:** 5 basis points per trade and borrowing at cash + 1%/yr.
5. **Monthly rebalancing** is frequent enough to capture trends but slow enough to
   filter daily noise (verified — faster rebalancing performs worse).
6. **No look-ahead:** every decision uses only data available at decision time.

---

## 5. The strategy in detail — the processes

The model makes four decisions, re-evaluated at each month-end.

### 5.1 Universe (what it can hold)
Nine liquid, total-return ETFs spanning three macro "buckets" that trend for
*different* reasons, so they rarely all fall at once:

- **Equities (risk-on):** SPY (US), EFA (intl developed), EEM (emerging)
- **Bonds (safety/rates):** IEF (7–10y Treasuries), TLT (20y+), LQD (IG credit)
- **Real assets (inflation):** GLD (gold), DBC (commodities), VNQ (REITs)
- plus **BIL** (T-bills) as the cash/risk-free leg.

### 5.2 Decision 1 — what to own (the trend signal)
For each asset, measure whether it is trending up across three horizons (3, 6, 12
months). The use of *multiple* horizons (rather than one "magic" lookback) is a
deliberate anti-overfitting choice.

### 5.3 Decision 2 — how much of each (risk-based sizing)
Hold trending assets weighted by **conviction ÷ volatility-scaling**, so positions
are balanced by risk rather than dollars (a calm bond and a wild emerging-market
fund don't get the same weight). Non-trending assets rotate to **cash**.

### 5.4 Decision 3 — total risk (volatility targeting + leverage)
Estimate the whole portfolio's volatility from the covariance matrix and scale
exposure to hit a **18% volatility target**, capped at **2.1× leverage**. Low-vol
environments → lever up; turbulent → de-risk toward cash.

### 5.5 Decision 4 — blend with the S&P 500
Run the trend sleeve and SPY side by side and split capital between them by
**risk parity** (inverse volatility), then lever the blend to the vol target.

![Allocation over time](allocation_chart.png)

*The model's adaptivity, visualised: heavy cash (grey) in the 2008 crash and again
in 2022 when bonds failed; equities (blue) dominate in calm bull markets. It rides
whatever trends and steps aside from what doesn't — no forecasting required.*

---

## 6. The mathematics

Let `P_{i,t}` be the price of asset *i* at time *t*, and `r_{i,t}` its daily return.

**Trend signal** (net conviction in [−1, 1], averaged over lookbacks
`L ∈ {63, 126, 252}` trading days):

```
s_i = (1/3) · Σ_L  sign( P_{i,t} / P_{i,t−L} − 1 )
pos_i = max(s_i, 0)                      # long-or-flat
```

**Risk-based weights** (σ = trailing volatility; p = 0 here, i.e. conviction-tilted
to lean into strong trends):

```
raw_i = pos_i / σ_i^p
w_i   = raw_i / Σ_j |raw_j|              # normalise
```

**Volatility targeting** (Σ = covariance matrix of trailing returns):

```
σ_port = sqrt( wᵀ Σ w )
scale  = min( L_max ,  σ_target / σ_port )      # L_max = 2.1, σ_target = 18%
w_i   ← w_i · scale
```

**Risk-parity blend** between the trend sleeve (T) and SPY (S):

```
w_T = (1/σ_T) / ( 1/σ_T + 1/σ_S ) ,   w_S = 1 − w_T
blend = w_T · r_T + w_S · r_S
```

**Leverage with financing** (rf = cash rate; borrow at rf + 1%):

```
L_t      = min( L_cap ,  σ_target / σ_blend )
return_t = rf + L_t·(blend − rf) − max(L_t−1, 0)·(spread/252)
```

**Performance statistics:**

```
Sharpe  = mean(return − rf) / std(return) · √252
Sortino = mean(return − rf) / downside-deviation · √252
MaxDD   = min( equity_t / running-max(equity) − 1 )
```

**The inclusion criterion** — the single rule that governed every "should we add
this?" decision: a new return stream improves the portfolio only if

```
S_new  >  ρ · S_existing
```

i.e. its Sharpe must exceed its correlation to the existing book times the book's
Sharpe. *Low correlation is necessary but not sufficient — the stream must also
earn enough on its own.* This rule correctly predicted every accept/reject below.

---

## 7. Results in detail

**Headline (2008–2026, after costs):** see §1.

**Win rate & expectancy** — the model wins *less often* than SPY yet makes more:

| | Model | SPY |
|---|---|---|
| Win rate (months) | 64% | 67% |
| Avg winning month | +4.0% | +3.5% |
| Avg losing month | −3.8% | −4.0% |
| Win/loss size ratio | **1.05** | 0.88 |

This is the essence of trend-following: **you don't need to be right more often;
you need your wins bigger than your losses.** It loses small (worst year −15% vs
SPY's −34%) and lets winners run.

**Crisis performance** — the durable edge:

![Crisis performance](crisis_chart.png)

| Crisis | Model | SPY |
|---|---|---|
| GFC 2008–09 | **+2%** | −50% |
| COVID 2020 | −9% | −33% |
| 2022 bear | −14% | −24% |

**Costs** (already subtracted from all figures): ~1.1%/yr total — 0.3% trading +
0.8% financing on the average 1.8× leverage.

---

## 8. Why we trust it — validation against overfitting

A good backtest is easy to fake. This one was stress-tested hard:

- **Parameter robustness:** across **225 parameter combinations**, *100% beat SPY*
  on both Sharpe and drawdown, in a tight band (0.66–0.84). The chosen config sits
  at the *median*, not cherry-picked at the peak — the signature of a robust edge,
  not a curve-fit one.
- **Out-of-sample split:** the edge held in *both* halves of history.
- **Walk-forward construction:** blend weights and leverage use only trailing data.
- **~A dozen rejected "improvements":** skip-month, long/short shorting, a
  mean-reversion sleeve, every universe expansion (equity ETFs, single commodities,
  individual stocks, currencies, intl bonds — the "futures universe"), drawdown
  circuit-breakers, faster rebalancing, and trailing stops were all **tested and
  discarded** because they didn't survive honest scrutiny. We tested to *discard*,
  not to *maximise* — the healthy direction.
- **Two real bugs caught:** a look-ahead trailing-stop that manufactured fake
  Sharpe, and a warm-up period that mis-counted the CAGR denominator.

---

## 9. What it means now

The strategy is a **complete, validated, survivable v1.** It beats the S&P on every
metric that matters, with a real economic rationale (the momentum premium +
diversification), and it has survived an unusually thorough overfitting gauntlet.

Its character: **a defensive compounder.** It will *trail* the S&P in calm bull
markets (it beat SPY's rolling 3-year Sharpe in only 36% of windows) and *win* in
and around crises. Holding it requires the temperament to underperform in good
times in exchange for protection in bad times — that trade-off *is* the product.

---

## 10. What it means going forward

**The biggest forward risk is regime change**, and one already happened. From 1981
to 2020, a 40-year **bond bull market** (falling rates) made bonds both a strong
return source and a reliable crash hedge. That tailwind **ended in 2022**, when
inflation forced rate hikes and stocks *and* bonds fell together. The model's
Sharpe in that new regime fell from its golden-era **0.82 (2008–21) to 0.54
(2022–26)** — still beating SPY and *crushing* a static 60/40 portfolio (which
collapsed to 0.32), but a clear degradation.

**Why it degraded gracefully rather than broke:** it is *adaptive*. It rotated out
of bonds into cash on its own (bond weight fell from ~50% to ~1% by 2022), and cash
now yields ~4.5% instead of ~0%, partly offsetting the lost bond engine.

**Stagflation:** the regime entirely absent from our 2008–2026 data is a sustained
1970s-style stagflation. Reconstructing 1970–1982 (real stocks/bonds/cash data +
documented gold and CPI), the model's core logic earned **+12.8% per year *after*
inflation while stocks delivered −0.1% real** — by rotating up to ~78% into gold.
The mechanism that protects it (ride what trends, abandon what doesn't) is the same
one that powered trend-followers through the actual 1970s.

**Forward expectations (be conservative):** the headline 0.75 Sharpe / 14.4% CAGR
blends a favourable regime with the harder new one. Plan around the **new-regime /
haircut numbers** instead: a 10-year Monte Carlo with a realistic haircut projects
a **median of ~$261,000 per $100,000 (~10%/yr)**, a worst-5% of ~$119,000, and a
~2% chance of ending below the starting value. Treat 0.75 / 14.4% as the
favourable-regime *ceiling*, not the expectation.

---

## 11. Honest limitations

- **One historical path.** 18 years (ETF history) plus a reconstructed 1970s. The
  backtest cannot contain a regime worse than anything in the sample.
- **Regime dependence.** The strong results lean partly on a bond-bull tailwind
  that has ended; diversification will be harder-won going forward.
- **Negative skew under leverage** (~−0.5) — the residual tail risk we capped
  leverage (2.1×) to contain; a sudden multi-asset overnight gap is the worst case.
- **Near the ceiling for an ETF universe.** Pushing Sharpe/CAGR meaningfully higher
  requires the *real* futures universe (50–100 markets with actual futures, not ETF
  proxies, which were tested and *hurt*) or a new uncorrelated premium (carry) —
  both larger projects.
- **No live track record yet.** The only truly unseen data is the future.

---

## 12. Conclusion & next steps

We set out to beat the S&P 500 on Sharpe, CAGR, and max-drawdown with a real,
low-bias edge — and achieved it, the honest way. The deliverable is not just a
strategy but a *methodology*: a disciplined, falsifiable research process in which
most plausible ideas were tested and *rejected*, and the survivors earned their
place.

**The single remaining step that would raise confidence further is forward /
paper trading** — connecting the model to a broker API and tracking it live, the
only genuinely out-of-sample test that exists.

---

### Appendix — code map
| File | Role |
|---|---|
| `data.py` | Universe + data download/caching |
| `signals.py` | Trend signal |
| `sizing.py` | Inverse-vol + vol targeting |
| `backtest.py` | Look-ahead-safe engine + costs |
| `strategy_v2.py` | Improved signal, modes, knobs |
| `portfolio.py` | **The final model** (dynamic blend + leverage) |
| `metrics.py` / `final_report.py` | Performance metrics & dashboard |
| `validate.py` / `overfitting_audit.py` | Bias guards & robustness |
| `simulate.py` | $100k history + forward Monte Carlo |
| `regime_robustness.py` / `stagflation_test.py` | Regime & stagflation stress |
| `equity_curve.py` / `generate_charts.py` | Charts |

*Backtested results are not a guarantee of future performance. This document is a
research write-up, not investment advice.*
