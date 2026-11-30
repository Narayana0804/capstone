import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report

from scratch.rebuild_clean_dataset import full_df

# Exclude metadata and exclude leaky geology columns
excluded = {'site_id', 'name', 'lat', 'lon', 'label', 'kind', 'country', 'group', 'ref', 'geo_lithology_lr', 'geo_log_lr'}
feature_cols = sorted(c for c in full_df.columns if c not in excluded)
print(f"Feature count: {len(feature_cols)}")

# 70/30 spatial split by group
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, test_idx = next(gss.split(full_df, groups=full_df["group"]))

train_df = full_df.iloc[train_idx].reset_index(drop=True)
test_df = full_df.iloc[test_idx].reset_index(drop=True)

print(f"Train size: {len(train_df)} (Mn: {(train_df.label==1).sum()}, Non-Mn: {(train_df.label==0).sum()})")
print(f"Test size:  {len(test_df)} (Mn: {(test_df.label==1).sum()}, Non-Mn: {(test_df.label==0).sum()})")

X_train = train_df[feature_cols].copy()
meds = X_train.median().to_dict()
X_tr = X_train.fillna(meds).to_numpy(float)
y_tr = train_df['label'].to_numpy(int)

X_test = test_df[feature_cols].fillna(meds).to_numpy(float)
y_te = test_df['label'].to_numpy(int)

rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=4, class_weight='balanced', random_state=42)
rf.fit(X_tr, y_tr)

gb = GradientBoostingClassifier(n_estimators=120, learning_rate=0.04, max_depth=4, random_state=42)
gb.fit(X_tr, y_tr)

# Test evaluation
p_rf_test = rf.predict_proba(X_test)[:, 1]
p_gb_test = gb.predict_proba(X_test)[:, 1]

auc_rf = roc_auc_score(y_te, p_rf_test)
auc_gb = roc_auc_score(y_te, p_gb_test)

print(f"\nRandom Forest Holdout ROC-AUC: {auc_rf:.4f}, Accuracy: {accuracy_score(y_te, (p_rf_test >= 0.5)):.2%}")
print(f"Gradient Boosting Holdout ROC-AUC: {auc_gb:.4f}, Accuracy: {accuracy_score(y_te, (p_gb_test >= 0.5)):.2%}")

# Now test specifically on Indian packages
pkg_sub = full_df[full_df.site_id.str.startswith('PKG_')].reset_index(drop=True)
X_pkg = pkg_sub[feature_cols].fillna(meds).to_numpy(float)
p_pkg_rf = rf.predict_proba(X_pkg)[:, 1]
p_pkg_gb = gb.predict_proba(X_pkg)[:, 1]

print("\n--- Model Predictions on Indian Image Packages ---")
print(f"{'Package':25s} | {'True':4s} | {'RF Prob':7s} | {'GB Prob':7s} | {'Ensemble':7s}")
for i, r in pkg_sub.iterrows():
    p_ens = (p_pkg_rf[i] + p_pkg_gb[i]) / 2.0
    print(f"{r['name'][:25]:25s} | {r['label']:4d} | {p_pkg_rf[i]:7.4f} | {p_pkg_gb[i]:7.4f} | {p_ens:7.4f}")
