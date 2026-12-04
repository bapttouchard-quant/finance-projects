import sys
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from xgboost import plot_importance, plot_tree
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit

import yfinance as yf
from garch import garch_forecast

# Time series decomposition
from statsmodels.tsa.seasonal import seasonal_decompose

# Chart drawing
import plotly as py
import plotly.io as pio
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import download_plotlyjs, init_notebook_mode, plot, iplot

# Mute sklearn warnings
from warnings import simplefilter
simplefilter(action='ignore', category=FutureWarning)
simplefilter(action='ignore', category=DeprecationWarning)


# Change default background color for all visualizations
layout=go.Layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(250,250,250,0.8)')
fig = go.Figure(layout=layout)
templated_fig = pio.to_templated(fig)
pio.templates['my_template'] = templated_fig.layout.template
pio.templates.default = 'my_template'

ticker = input("Enter a Ticker: ").strip().upper()
df = yf.download(ticker, start= "2000-01-01", end= "2026-01-01", multi_level_index=False ,auto_adjust=True)
if df.empty:
    print(f"No data available for {ticker}. Please choose another Ticker")
    sys.exit()
df = df.reset_index()

"""
fig = make_subplots(rows=2, cols=1)

fig.add_trace(go.Ohlc(x=df.Date,
                      open=df.Open,
                      high=df.High,
                      low=df.Low,
                      close=df.Close,
                      name='Price'), row=1, col=1)

fig.add_trace(go.Scatter(x=df.Date, y=df.Volume, name='Volume'), row=2, col=1)

fig.update(layout_xaxis_rangeslider_visible=False)
fig.show()
"""

#Technical Indicators
df['EMA_9'] = df['Close'].ewm(span=9).mean().shift()
df['SMA_5'] = df['Close'].rolling(5).mean().shift()
df['SMA_10'] = df['Close'].rolling(10).mean().shift()
df['SMA_15'] = df['Close'].rolling(15).mean().shift()
df['SMA_30'] = df['Close'].rolling(30).mean().shift()

#Distances from EMA/SMA
df['dist_EMA_9'] = df['Close'] / df['EMA_9'] - 1
df['dist_SMA_5'] = df['Close'] / df['SMA_5'] - 1
df['dist_SMA_10'] = df['Close'] / df['SMA_10'] - 1
df['dist_SMA_15'] = df['Close'] / df['SMA_15'] - 1
df['dist_SMA_30'] = df['Close'] / df['SMA_30'] - 1

fig = go.Figure()
fig.add_trace(go.Scatter(x=df.Date, y=df.EMA_9, name='EMA 9'))
fig.add_trace(go.Scatter(x=df.Date, y=df.SMA_5, name='SMA 5'))
fig.add_trace(go.Scatter(x=df.Date, y=df.SMA_10, name='SMA 10'))
fig.add_trace(go.Scatter(x=df.Date, y=df.SMA_15, name='SMA 15'))
fig.add_trace(go.Scatter(x=df.Date, y=df.SMA_30, name='SMA 30'))
fig.add_trace(go.Scatter(x=df.Date, y=df.Close, name='Close', opacity=0.2))


#RSI
def relative_strength_idx(df, n=14):
    close = df['Close']
    delta = close.diff()
    delta = delta[1:]
    pricesUp = delta.copy()
    pricesDown = delta.copy()
    pricesUp[pricesUp < 0] = 0
    pricesDown[pricesDown > 0] = 0
    rollUp = pricesUp.rolling(n).mean()
    rollDown = pricesDown.abs().rolling(n).mean()
    rs = rollUp / rollDown
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

df['RSI'] = relative_strength_idx(df).fillna(0)

rets = df.set_index('Date')['Close'].pct_change().dropna()
train_end = df['Date'].iloc[int(len(df) * 0.6)]
garch_vol = garch_forecast(rets, train_end=train_end)
df['garch_vol'] = df['Date'].map(garch_vol)
df['garch_vol_rel'] = df['garch_vol'] / df['garch_vol'].rolling(252).mean()


fig = go.Figure(go.Scatter(x=df.Date, y=df.RSI, name='RSI'))

df['Close'] = df['Close'].shift(-1)

df = df.iloc[33:] 
df = df[:-1]

df.index = range(len(df))


"""fig = go.Figure()
fig.add_trace(go.Scatter(x=train_df.Date, y=train_df.Close, name='Training'))
fig.add_trace(go.Scatter(x=valid_df.Date, y=valid_df.Close, name='Validation'))
fig.add_trace(go.Scatter(x=test_df.Date,  y=test_df.Close,  name='Test'))
fig.show()"""


df['target'] = df['Close'].pct_change().shift(-1)
df = df.dropna()

df = df.reset_index(drop=True)

#Test split
test_size = 0.20
valid_size = 0.20

test_split_idx  = int(df.shape[0] * (1-test_size))
valid_split_idx = int(df.shape[0] * (1-(valid_size+test_size)))

train_df = df.loc[:valid_split_idx]                   
valid_df = df.loc[valid_split_idx+1:test_split_idx]   
test_df  = df.loc[test_split_idx+1:]                  

drop_cols = ['Date', 'Volume', 'Open', 'Low', 'High']
train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=drop_cols)
valid_df = valid_df.drop(columns=drop_cols)

features = ['RSI', 'dist_EMA_9', 'dist_SMA_5', 'dist_SMA_10', 'dist_SMA_15', 'dist_SMA_30', 'garch_vol', 'garch_vol_rel']

y_train = train_df['target']
X_train = train_df[features]

y_valid = valid_df['target']
X_valid = valid_df[features]

y_test = test_df['target']
X_test = test_df[features]

parameters = {
    'n_estimators': [100, 200, 300, 400],
    'learning_rate': [0.001, 0.005, 0.01, 0.05],
    'max_depth': [8, 10, 12, 15],
    'gamma': [0.001, 0.005, 0.01, 0.02],
    'random_state': [42]
}

eval_set = [(X_train, y_train), (X_valid, y_valid)]

tscv = TimeSeriesSplit(n_splits=5)

model = xgb.XGBRegressor(objective='reg:squarederror')
clf = GridSearchCV(model, parameters, n_jobs=-1, cv= tscv, scoring = 'neg_root_mean_squared_error')

clf.fit(X_train, y_train)

baseline_pred = [0] * len(y_valid)
baseline_rmse = mean_squared_error(y_valid, baseline_pred) ** 0.5
"""print(baseline_rmse)

print(clf.best_params_)
print(clf.best_score_)
"""
valid_pred = clf.best_estimator_.predict(X_valid)
valid_rmse = mean_squared_error(y_valid, valid_pred) ** 0.5

mean_pred = [y_train.mean()] * len(y_valid)
mean_rmse = mean_squared_error(y_valid, mean_pred) ** 0.5

def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5

valid_pred = clf.best_estimator_.predict(X_valid)
zero_pred  = np.zeros(len(y_valid))              
mean_pred  = np.full(len(y_valid), y_train.mean()) 

rmse_zero = rmse(y_valid, zero_pred)
rmse_mean = rmse(y_valid, mean_pred)
rmse_xgb  = rmse(y_valid, valid_pred)
improvement = (rmse_mean - rmse_xgb) / rmse_mean * 100


spread_ratio = valid_pred.std() / y_valid.std() * 100


dir_acc_xgb = (np.sign(valid_pred) == np.sign(y_valid)).mean() * 100
dir_acc_up  = (y_valid > 0).mean() * 100         

train_start = df.loc[0, 'Date']
train_end   = df.loc[valid_split_idx, 'Date']
valid_start = df.loc[valid_split_idx + 1, 'Date']
valid_end   = df.loc[test_split_idx, 'Date']


if improvement > 1 and dir_acc_xgb > dir_acc_up:
    verdict = "Possible signal: the model beats both baselines. Worth a final check on the test set."
else:
    verdict = "No meaningful signal: the model does about as well as predicting the average day."


print("=" * 60)
print(f"XGBoost next-day return model: {ticker}")
print("=" * 60)
print(f"Data: {train_start:%Y-%m-%d} to {df['Date'].iloc[-1]:%Y-%m-%d} ({len(df):,} trading days)")
print(f"  Train:      {train_start:%Y-%m-%d} to {train_end:%Y-%m-%d}  ({len(X_train):,} days)")
print(f"  Validation: {valid_start:%Y-%m-%d} to {valid_end:%Y-%m-%d}  ({len(X_valid):,} days)")
print(f"  Test:       held out, not used yet ({len(X_test):,} days)")
print()
print(f"Grid search: {len(clf.cv_results_['params'])} combinations, {tscv.n_splits} time-ordered folds")
print(f"  Best params:  {clf.best_params_}")
print(f"  Best CV RMSE: {-clf.best_score_:.5f}")
print()
print("Validation RMSE (lower = better)")
print(f"  Baseline 'always 0':        {rmse_zero:.5f}")
print(f"  Baseline 'training mean':   {rmse_mean:.5f}")
print(f"  XGBoost:                    {rmse_xgb:.5f}")
print(f"  Improvement vs mean:        {improvement:.2f}%")
print()
print(f"Prediction spread: {spread_ratio:.1f}% of the real returns' spread")
print(f"Direction correct: XGBoost {dir_acc_xgb:.1f}% vs 'always up' {dir_acc_up:.1f}%")
print()
print(f"Verdict: {verdict}")
