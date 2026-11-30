import pandas as pd
import numpy as np
from mn_platform.d6_manganese_ai.train import load_model_bundle

bnd = load_model_bundle('rf')
m = bnd['model']
cols = bnd['feature_cols']

df = pd.read_parquet('data/manganese_ai/dataset.parquet')
tr = df[df.kind.isin(['mn', 'other', 'ground'])]
ind = df[df.kind == 'india_check']

print("Random Forest on India Checks:")
X_ind = ind[cols].to_numpy(float)
probs = m.predict_proba(X_ind)[:, 1]
for i, r in ind.reset_index().iterrows():
    print(f"{r['name']:35s} | True: {r.label} | RF Prob: {probs[i]:.4f}")

# Check feature importances of RF
rf_imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
print("\nTop 15 RF feature importances:")
print(rf_imp.head(15))
