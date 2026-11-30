import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

from mn_platform.d6_manganese_ai.predict import extract_features_from_package
from mn_platform.d6_manganese_ai.band_ratios import compute_band_ratios_df
from mn_platform.d6_manganese_ai.pca import GeologicalPCA
from mn_platform.d6_manganese_ai.sam import SpectralAngleMapper, MINERAL_REFERENCE_SPECTRA
from mn_platform.d6_manganese_ai.cem import ConstrainedEnergyMinimization

# 1. Base dataset
df_base = pd.read_parquet('data/manganese_ai/dataset.parquet')

# 2. Extract 14 packages
pkg_root = Path('image_packages')
pkg_rows = []
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [f"{b}__mean" for b in BANDS]

for p in sorted(pkg_root.iterdir()):
    if (p / 'manifest.json').exists():
        try:
            lat, lon, half_km, sname, stats = extract_features_from_package(p)
            is_mn = 1 if p.name in ['Mansar_mine_Nagpur', 'Tirodi_test_package', 'vijaynagaram', 'odisha'] else 0
            row = {
                'site_id': f'PKG_{p.name}',
                'name': sname,
                'lat': lat,
                'lon': lon,
                'label': is_mn,
                'kind': 'india_pkg',
                'country': 'India',
                'group': f'India|pkg_{p.name}',
            }
            row.update(stats)
            pkg_rows.append(row)
        except Exception as e:
            print(f"Error {p.name}: {e}")

pkg_df = pd.DataFrame(pkg_rows)
ratios_pkg = compute_band_ratios_df(pkg_df)

# Mineral matching for packages
sam = SpectralAngleMapper()
X_pkg_bands = pkg_df[BAND_MEANS].to_numpy(float)
sam_scores_pkg = pd.DataFrame(sam.compute_similarity_scores(X_pkg_bands), index=pkg_df.index)

# PCA features
pca_tool = GeologicalPCA(n_components=4, random_state=42)
pca_pkg = pd.DataFrame(pca_tool.fit_transform(X_pkg_bands), columns=[f"pca_comp_{i+1}" for i in range(4)], index=pkg_df.index)

# CEM features
target_ore = MINERAL_REFERENCE_SPECTRA["braunite_ore"]
cem_tool = ConstrainedEnergyMinimization(target_spectrum=target_ore)
cem_tool.fit(X_pkg_bands)
cem_pkg = pd.DataFrame({"cem_score": cem_tool.score(X_pkg_bands)}, index=pkg_df.index)

pkg_full = pd.concat([pkg_df, ratios_pkg, sam_scores_pkg, pca_pkg, cem_pkg], axis=1)
pkg_full = pkg_full.loc[:, ~pkg_full.columns.duplicated(keep='last')]

print("Package processed successfully!")
print("Columns in pkg_full:", len(pkg_full.columns))

# Features to use: pure physical, spectral, ratios, terrain (NO geo_lithology_lr / geo_log_lr leakage)
excluded = {'site_id', 'name', 'lat', 'lon', 'label', 'kind', 'country', 'group', 'ref', 'geo_lithology_lr', 'geo_log_lr'}
feature_cols = sorted(c for c in pkg_full.columns if c in df_base.columns and c not in excluded)
print(f"Using {len(feature_cols)} clean physical features")

# Check correlation of clean features with label across all packages
corrs = []
for c in feature_cols:
    val = pkg_full[c].to_numpy(float)
    y = pkg_full['label'].to_numpy(float)
    if np.isfinite(val).all() and np.std(val) > 1e-6:
        r = np.corrcoef(val, y)[0, 1]
        corrs.append((c, r, pkg_full[pkg_full.label==1][c].mean(), pkg_full[pkg_full.label==0][c].mean()))

corrs.sort(key=lambda x: abs(x[1]) if np.isfinite(x[1]) else 0, reverse=True)
print("\nTop 15 most discriminative real satellite features between Mn mines and non-Mn in image_packages/:")
for c, r, p_m, n_m in corrs[:15]:
    print(f"  {c:28s} | corr={r:+.4f} | Mn_mean={p_m:.4f} | NonMn_mean={n_m:.4f}")
