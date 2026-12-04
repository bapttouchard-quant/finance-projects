import numpy as np
import pandas as pd
from arch import arch_model
import yfinance as yf

def garch_forecast(returns, train_end, h=1):
    r = returns * 100                                   

    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(last_obs=train_end, disp="off")        
    fixed = am.fix(res.params)                          

    fc = fixed.forecast(horizon=h, start=0, reindex=True)  
    return np.sqrt(fc.variance.sum(axis=1)) / 100

if __name__ == "__main__":
    
    px = yf.download("SPY", start="2000-01-01", end="2026-01-01", auto_adjust=True)["Close"].squeeze()
    rets = px.pct_change().dropna()
    vol = garch_forecast(rets, train_end="2018-12-31")
    print(vol.tail())
    print(vol.describe())