import pandas as pd
import numpy as np
from mn_platform.d6_manganese_ai.dataset_builder import get_spatial_train_test_split, get_feature_columns

df = pd.read_parquet('data/manganese_ai/dataset.parquet')
tr, te, ind = get_spatial_train_test_split(df)
cols = get_feature_columns(df)

print(f"Train samples: {len(tr)} (pos={sum(tr.label==1)}, neg={sum(tr.label==0)})")
print(f"Test samples:  {len(te)} (pos={sum(te.label==1)}, neg={sum(te.label==0)})")
print(f"India samples: {len(ind)} (pos={sum(ind.label==1)}, neg={sum(ind.label==0)})")

# Compare feature correlations with label in training set
corrs = []
for c in cols:
    v = tr[c].to_numpy(float)
    y = tr['label'].to_numpy(float)
    valid = np.isfinite(v)
    if valid.sum() > 20:
        r = np.corrcoef(v[valid], y[valid])[0, 1]
        corrs.append((c, r, tr[tr.label==1][c].mean(), tr[tr.label==0][c].mean()))

corrs.sort(key=lambda x: abs(x[1]) if np.isfinite(x[1]) else 0, reverse=True)
print("\nTop 20 correlated features with label in TRAIN set:")
for c, r, p_m, n_m in corrs[:20]:
    print(f"{c:30s} | corr={r:+.4f} | pos_mean={p_m:.4f} | neg_mean={n_m:.4f}")
