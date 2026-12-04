import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

panel = pd.read_csv("labels_monthly.csv", index_col=0, parse_dates=True)
features = ["mom_12_1", "rev_1m", "dist_high", "vol_ratio"]

months = panel.index.unique()
groups = {m: g for m, g in panel.groupby(level=0)}
rng = np.random.default_rng(42)
B = 500

results = {f: [] for f in features}
for b in range(B):
    sample_months = rng.choice(months, size=len(months), replace=True)
    boot = pd.concat([groups[m] for m in sample_months])
    for f in features:
        results[f].append(roc_auc_score(boot["label"], -boot[f]))

for f in features:
    point = roc_auc_score(panel["label"], -panel[f])
    lo, hi = np.percentile(results[f], [2.5, 97.5])
    print(f"{f:10s} AUC {point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")