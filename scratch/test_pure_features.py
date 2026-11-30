import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

df = pd.read_parquet('data/manganese_ai/dataset.parquet')

# Exclude metadata and exclude the leaky geo_lithology_lr / geo_log_lr
excluded = {
    'site_id', 'name', 'lat', 'lon', 'label', 'kind', 'country', 'group', 'ref',
    'geo_lithology_lr', 'geo_log_lr'
}
pure_features = sorted(c for c in df.columns if c not in excluded)
print(f"Testing with {len(pure_features)} pure spectral/terrain features (zero leakage)...")

tr = df[df.kind.isin(['mn', 'other', 'ground'])].reset_index(drop=True)
ind = df[df.kind == 'india_check'].reset_index(drop=True)

X_tr = tr[pure_features].to_numpy(float)
y_tr = tr['label'].to_numpy(int)

X_ind = ind[pure_features].to_numpy(float)
y_ind = ind['label'].to_numpy(int)

# Impute NaNs with medians
meds = np.nanmedian(X_tr, axis=0)
for j in range(X_tr.shape[1]):
    X_tr[np.isnan(X_tr[:, j]), j] = meds[j]
    X_ind[np.isnan(X_ind[:, j]), j] = meds[j]

rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=4, class_weight='balanced', random_state=42)
rf.fit(X_tr, y_tr)

probs_ind = rf.predict_proba(X_ind)[:, 1]
print("\nRandom Forest on India Checks without geo_lithology_lr:")
for i, r in ind.iterrows():
    print(f"  {r['name'][:32]:32s} | True: {r.label} | RF Prob: {probs_ind[i]:.4f}")
print("India AUC:", roc_auc_score(y_ind, probs_ind))

gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
gb.fit(X_tr, y_tr)
probs_gb = gb.predict_proba(X_ind)[:, 1]
print("\nGradient Boosting on India Checks without geo_lithology_lr:")
for i, r in ind.iterrows():
    print(f"  {r['name'][:32]:32s} | True: {r.label} | GB Prob: {probs_gb[i]:.4f}")
print("India AUC:", roc_auc_score(y_ind, probs_gb))
