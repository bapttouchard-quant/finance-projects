import os
import requests
from io import StringIO
import numpy as np
import pandas as pd
import yfinance as yf
from garch import garch_forecast

from sklearn.metrics import roc_auc_score

K = 2
H = 21          # 1 month in trading days

url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}).text
sp500 = pd.read_html(StringIO(html))[0]
TICKERS = sp500["Symbol"].str.replace(".", "-", regex=False).tolist()
os.makedirs("prices", exist_ok=True)
print(len(TICKERS), "tickers")

def make_labels(ticker):
    path = f"prices/{ticker}.csv"
    if os.path.exists(path):
        px = pd.read_csv(path, index_col=0, parse_dates=True).squeeze("columns")
    else:
        px = yf.download(ticker, start="2000-01-01", end="2026-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
        if len(px) > 0:
            px.to_csv(path)
    px = px.dropna()
    if len(px[:"2018-12-31"]) < 756:
        raise ValueError("less than 3 years of history before 2019")
    rets = np.log(px).diff().dropna()
    if (rets == 0).mean() > 0.05:
        raise ValueError("stale prices (too many zero-return days)")
    sigma_h = garch_forecast(rets, train_end="2018-12-31", h=H)
    fwd = np.log(px.shift(-H) / px)
    df = pd.DataFrame({"fwd": fwd, "sigma_h": sigma_h}).dropna()
    df["z"] = df["fwd"] / df["sigma_h"]
    df["label"] = (df["z"] < -K).astype(int)
    df["mom_12_1"] = np.log(px.shift(21) / px.shift(252))
    df["rev_1m"] = np.log(px / px.shift(21))
    df["dist_high"] = px / px.rolling(252).max() - 1
    df["vol_ratio"] = rets.rolling(21).std() * np.sqrt(H) / df["sigma_h"]
    monthly = df.resample("ME").last().dropna()
    monthly["ticker"] = ticker
    return monthly

frames = []
for t in TICKERS:
    try:
        frames.append(make_labels(t))
    except Exception as e:
        print(t, "failed:", e)

print(len(frames), "stocks kept")
panel = pd.concat(frames)
panel.to_csv("labels_monthly.csv")
print(panel.shape)
print("panel base rate:", panel["label"].mean())
print(panel.groupby("ticker")["label"].mean().sort_values().tail())

features = ["mom_12_1", "rev_1m", "dist_high", "vol_ratio"]
print(panel.groupby("label")[features].mean())

for f in features:
    auc = roc_auc_score(panel["label"], -panel[f])
    print(f, round(auc, 3))