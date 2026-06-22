"""
STAGFLATION STRESS TEST (1970-1983) — the regime missing from our ETF data.
===========================================================================

Our ETFs start 2007, so the model has never seen a sustained 1970s stagflation
(high inflation + weak stocks + weak bonds for a decade). We reconstruct that era:
  * Stocks  : ^GSPC price + ~4%/yr div (approx total return)      [real yfinance]
  * Bonds   : 10y T-bond TR rebuilt from ^TNX yields (carry - D*dY)[real yfinance]
  * Cash    : ^IRX 13-week T-bill yield                            [real yfinance]
  * Gold    : documented year-end London fix, interpolated monthly [published data]
  * CPI     : documented annual inflation (for REAL returns)       [published data]

Then we run the model's CORE LOGIC (monthly absolute-momentum rotation, inverse-vol
sized, hold trend / else cash) and compare to stocks and a static 60/40.

CAVEATS: illustrative, unlevered, gold is annual-interpolated, commodities omitted
(gold proxies the inflation hedge; real commodities would have helped MORE). The
point is the MECHANISM, not a precise P&L.
"""
import numpy as np, pandas as pd, yfinance as yf

# documented year-end gold (London PM fix, USD/oz) and annual CPI inflation %
GOLD_YE = {1969:35.2,1970:37.4,1971:43.5,1972:64.9,1973:112.25,1974:186.5,
           1975:140.25,1976:134.5,1977:164.95,1978:226.0,1979:512.0,1980:589.5,
           1981:397.5,1982:448.0,1983:382.4}
CPI = {1970:5.6,1971:3.3,1972:3.4,1973:8.7,1974:12.3,1975:6.9,1976:4.9,1977:6.7,
       1978:9.0,1979:13.3,1980:12.5,1981:8.9,1982:3.8,1983:3.8}


def build_1970s():
    raw = yf.download(["^GSPC","^TNX","^IRX"], start="1969-01-01", end="1984-01-01",
                      progress=False)["Close"].resample("ME").last()
    idx = raw.index
    # stocks: price return + ~4%/yr dividends
    stk = raw["^GSPC"].pct_change() + 0.04/12
    # yields: ^TNX/^IRX quoted in percent (e.g. 7.5). to decimal:
    y10 = raw["^TNX"]/100.0
    ybill = raw["^IRX"]/100.0
    # 10y bond total return: carry + price change (duration ~7)
    bond = y10.shift(1)/12 - 7.0*(y10 - y10.shift(1))
    cash = ybill.shift(1)/12
    # gold: log-interpolate year-end fixes to monthly
    gseries = pd.Series({pd.Timestamp(f"{y}-12-31"): p for y,p in GOLD_YE.items()})
    gold_px = np.exp(np.log(gseries).reindex(idx.union(gseries.index)).interpolate("time")).reindex(idx)
    gold = gold_px.pct_change()
    # monthly CPI from annual
    infl = pd.Series({pd.Timestamp(f"{y}-12-31"): (1+c/100)**(1/12)-1 for y,c in CPI.items()})
    infl = infl.reindex(idx).interpolate().bfill().ffill()
    df = pd.DataFrame({"Stocks":stk,"Bonds":bond,"Gold":gold,"Cash":cash,"infl":infl}).dropna()
    return df


def trend_model(df):
    assets = ["Stocks","Bonds","Gold"]
    r = df[assets]
    mom = r.rolling(12).apply(lambda x:(1+x).prod()-1)        # 12m momentum
    vol = r.rolling(12).std()
    out = pd.Series(index=df.index, dtype=float)
    for t in range(13, len(df)):
        d = df.index[t]
        elig = mom.iloc[t-1] > 0                               # trend up? (use t-1 -> no look-ahead)
        w = (elig/vol.iloc[t-1]).replace([np.inf,np.nan],0)
        w[w<0]=0
        ws = w/w.sum() if w.sum()>0 else w*0
        invested = (ws*r.iloc[t]).sum()
        out.iloc[t] = invested + (1-ws.sum())*df["Cash"].iloc[t]  # rest in cash
    return out.dropna()


if __name__ == "__main__":
    df = build_1970s()
    m = trend_model(df)
    sl = slice("1970-01-01","1982-12-31")
    stocks = df["Stocks"].reindex(m.index)
    sixty40 = 0.6*df["Stocks"]+0.4*df["Bonds"]
    infl = df["infl"].reindex(m.index)

    def stats(x, name):
        x = x.loc[sl].dropna()
        nom = (1+x).prod()-1
        yrs = len(x)/12
        cagr = (1+nom)**(1/yrs)-1
        real = (1+cagr)/(1+infl.loc[sl].mean()*12)-1
        eq=(1+x).cumprod(); dd=(eq/eq.cummax()-1).min()
        # worst 1973-74
        bear = (1+x.loc["1973-01-01":"1974-12-31"]).prod()-1
        print(f"  {name:<14} nominalCAGR {cagr*100:5.1f}%  realCAGR {real*100:5.1f}%  "
              f"MaxDD {dd*100:5.1f}%   1973-74 {bear*100:+5.0f}%")

    print(f"Avg inflation 1970-82: {infl.loc[sl].mean()*12*100:.1f}%/yr\n")
    print("STAGFLATION 1970-1982 (unlevered; the model's core rotation logic):")
    stats(m, "Trend model")
    stats(stocks, "Stocks (S&P)")
    stats(sixty40, "60/40")
    # what did the model hold during the worst stretch?
    print("\nWhere the model rotated (avg weights):")
    # recompute weights for display
    r=df[["Stocks","Bonds","Gold"]]; mom=r.rolling(12).apply(lambda x:(1+x).prod()-1); vol=r.rolling(12).std()
    W=[]
    for t in range(13,len(df)):
        elig=mom.iloc[t-1]>0; w=(elig/vol.iloc[t-1]).replace([np.inf,np.nan],0); w[w<0]=0
        ws=w/w.sum() if w.sum()>0 else w*0; ws["Cash"]=1-ws.sum(); W.append(ws.rename(df.index[t]))
    W=pd.DataFrame(W)
    for a,b,lbl in [("1973-01-01","1974-12-31","1973-74 crash"),("1976-01-01","1980-12-31","late-70s inflation")]:
        print(f"  {lbl:<20} " + "  ".join(f"{c} {W.loc[a:b,c].mean()*100:2.0f}%" for c in ["Stocks","Bonds","Gold","Cash"]))
