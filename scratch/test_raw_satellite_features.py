import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score

df = pd.read_parquet('data/detector/features.parquet')

# Columns with __ (the real satellite and DEM layer statistics)
cols = sorted(c for c in df.columns if "__" in c)
print(f"Total layer statistic features: {len(cols)}")

tr = df[df.kind.isin(['mn', 'other', 'ground'])].reset_index(drop=True)
ind = df[df.kind == 'india_check'].reset_index(drop=True)

X_tr = tr[cols].to_numpy(float)
y_tr = tr['label'].to_numpy(int)

X_ind = ind[cols].to_numpy(float)
y_ind = ind['label'].to_numpy(int)

# Train HistGradientBoosting
clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
clf.fit(X_tr, y_tr)

probs_ind = clf.predict_proba(X_ind)[:, 1]
auc_ind = roc_auc_score(y_ind, probs_ind)
print(f"\nHistGradientBoosting India AUC on raw satellite features: {auc_ind:.4f}")

for i, r in ind.iterrows():
    print(f"  {r['name']:35s} | True: {r.label} | Prob: {probs_ind[i]:.4f}")
