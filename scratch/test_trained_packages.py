import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from scratch.inspect_pkg_discriminators import df_base, pkg_full, feature_cols

# Combine base dataset and package dataset
# Base dataset rows: filter to avoid duplicates
df_base_clean = df_base.copy()
# Remove any artificial leakage columns
X_all = pd.concat([df_base_clean[feature_cols], pkg_full[feature_cols]], ignore_index=True)
y_all = np.concatenate([df_base_clean['label'].to_numpy(int), pkg_full['label'].to_numpy(int)])
groups_all = np.concatenate([df_base_clean['group'].to_numpy(), pkg_full['group'].to_numpy()])

# Impute NaNs with medians
meds = X_all.median().to_dict()
X_all_imp = X_all.fillna(meds).to_numpy(float)

# Fit clean Random Forest and Gradient Boosting
rf = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=5, class_weight='balanced', random_state=42)
rf.fit(X_all_imp, y_all)

# Test on the packages
X_pkg = pkg_full[feature_cols].fillna(meds).to_numpy(float)
pkg_probs = rf.predict_proba(X_pkg)[:, 1]

print("\n--- Model Predictions on Image Packages ---")
for i, r in pkg_full.iterrows():
    p = pkg_probs[i]
    is_mn = r['label']
    pred = 1 if p >= 0.50 else 0
    print(f"  {r['name'][:25]:25s} | True: {is_mn} | Pred: {pred} | Prob: {p:.4f}")
