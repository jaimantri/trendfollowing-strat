# Diversified Trend + SPY Blend — a tradeable, low-bias strategy

A from-scratch quant strategy that aims to beat the S&P 500 (SPY) on **Sharpe,
CAGR, and max-drawdown** with a *real, low-overfitting-bias* edge — built and
stress-tested step by step.

## The core idea

1. **Diversified time-series trend ("trend sleeve").** Run one simple rule —
   *hold an asset if it's trending up, else go to cash* — across a multi-asset
   ETF universe (equities, bonds, real assets). Size positions by inverse
   volatility and target a portfolio vol. This sleeve has a great drawdown
   profile and zigs when stocks zag, but on its own it can't out-Sharpe a US
   equity bull market.
2. **The real edge = blend it with SPY.** The trend sleeve is only +0.28
   correlated to SPY. Combining two weakly-correlated streams produces a Sharpe
   *higher than either alone* (the one genuine free lunch in finance) and deletes
   most of SPY's −51% drawdown. Weights are set by **walk-forward risk parity**
   (re-estimated monthly from trailing vol — nothing optimized in-sample).
3. **Lever to taste.** The high-Sharpe blend is then levered (with financing
   cost + a hard cap + vol-targeting) to lift CAGR past SPY.

## Headline results (2008–2026, after trading + financing costs)

Final model: 9-asset universe, trend-strength tilt (`vol_power=0`), 18% vol
target, **2× leverage cap (survival constraint)**.

| Strategy | CAGR | Vol | Sharpe | MaxDD |
|---|---|---|---|---|
| SPY (benchmark) | 11.8% | 19.8% | 0.60 | −51.5% |
| Trend sleeve only | 7.9% | 9.2% | 0.74 | −15.6% |
| **Dynamic blend (unlevered)** | 9.5% | 10.4% | **0.81** | −18.7% |
| **Dynamic blend (~1.8× lev, 18% target, 2× cap)** | **13.1%** | 18.3% | **0.75** | **−32.8%** |

The levered blend **beats SPY on all three metrics** over the full period and the
2008–2017 half, and **nearly matches** the 2017–2026 melt-up (CAGR 14.2% vs 15.2%)
with far less drawdown.

### Why the 2× cap (survival)
At a 3× cap the model spends calm markets pinned at 3×, where a sudden −30%
multi-asset gap would mean ~−90% equity (ruin). The 2× cap halves that tail to
~−60% (deep but recoverable) for only ~1.5% CAGR, keeping ~all the bull upside.
Tested decisions that were **rejected**: skip-month, long/short (Path B), the
mean-reversion sleeve, and universe expansion (additions too correlated).
Levered negative skew (~−0.5) and a sudden-gap tail are the residual risks.

## Files (run in order)

| File | Step | What it does |
|---|---|---|
| `data.py` | 1 | Download + cache + sanity-check the ETF universe |
| `signals.py` | 2 | Time-series momentum trend score (ensemble of lookbacks) |
| `sizing.py` | 3 | Inverse-vol weighting + volatility targeting |
| `backtest.py` | 4 | Look-ahead-safe engine with transaction costs |
| `metrics.py` | 5 | Sharpe / CAGR / MaxDD / Calmar / skew vs SPY |
| `validate.py` | 6 | Out-of-sample split, parameter robustness, crisis stress |
| `strategy_v2.py` | — | Improved signal; Path A (long/flat) vs Path B (long/short) |
| `combine.py` | — | Static trend+SPY blend; proves the diversification edge |
| `portfolio.py` | — | **Capstone**: dynamic walk-forward blend + realistic leverage |

```bash
python data.py        # downloads & caches prices.csv (run once)
python portfolio.py   # the final strategy vs SPY across sub-periods
python validate.py    # the bias guards
```

## What makes this low-bias (not a curve-fit)

- One simple rule applied uniformly across assets — few researcher degrees of
  freedom.
- Parameter robustness: Sharpe is a broad plateau across 45 settings, not a spike.
- Walk-forward blend weights + a one-month execution shift — no look-ahead, no
  in-sample weight optimization.
- Edge confirmed in **both** halves of history and in **every** crisis tested.
- Costs and financing modeled throughout.
- Heuristics tested, not assumed: e.g. the skip-month convention was tried and
  *rejected* because it hurt this strategy (see `signals.py`).

## Honest limitations / next steps

- ~19 years is one sample; ETFs limit history to 2007+.
- Recent-decade (US melt-up) is hard for any diversified strategy.
- Negative skew under leverage is a real tail risk.
- Not modeled yet: taxes (turnover is high → short-term gains), slippage in
  size, borrow availability.
- **Next:** add an uncorrelated mean-reversion sleeve; broaden the universe;
  replace the inverse-vol heuristic with a factor regression; paper-trade via a
  broker API (e.g. Alpaca).
