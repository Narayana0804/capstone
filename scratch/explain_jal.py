import pandas as pd
import numpy as np
from mn_platform.d6_manganese_ai.train import load_model_bundle

df = pd.read_parquet('data/manganese_ai/dataset.parquet')
jalandhar = df[df.name.str.contains('Jalandhar')].iloc[0]
bnd = load_model_bundle('xgb')
m = bnd['model']
cols = bnd['feature_cols']

x_jal = jalandhar[cols].to_numpy(float).reshape(1, -1)
prob = m.predict_proba(x_jal)[0, 1]
print(f"Jalandhar XGBoost probability: {prob:.4f}")

# Tree importances
importances = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
print("\nTop 15 XGBoost feature importances:")
print(importances.head(15))

# Check values of top features in Jalandhar vs training positives vs training negatives
print("\nFeature comparison for top 10 features:")
tr = df[df.kind.isin(['mn', 'other', 'ground'])]
tr_pos = tr[tr.label == 1]
tr_neg = tr[tr.label == 0]

for c in importances.head(10).index:
    print(f"{c:30s} | Jal={x_jal[0, cols.index(c)]:.4f} | pos_mean={tr_pos[c].mean():.4f} | neg_mean={tr_neg[c].mean():.4f}")
