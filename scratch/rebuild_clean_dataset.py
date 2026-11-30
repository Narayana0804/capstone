import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

from mn_platform.shared.config import DATA, ROOT
from mn_platform.d6_manganese_ai.predict import extract_features_from_package
from mn_platform.d6_manganese_ai.band_ratios import compute_band_ratios_df
from mn_platform.d6_manganese_ai.pca import GeologicalPCA
from mn_platform.d6_manganese_ai.sam import SpectralAngleMapper, MINERAL_REFERENCE_SPECTRA
from mn_platform.d6_manganese_ai.cem import ConstrainedEnergyMinimization
from mn_platform.d6_manganese_ai.geological_features import GeologicalFeatureExtractor

# 1. Load base features from features.parquet
feat_raw_path = DATA / "detector" / "features.parquet"
base_df = pd.read_parquet(feat_raw_path)

BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [f"{b}__mean" for b in BANDS]

# 2. Extract features from real image packages
pkg_root = ROOT / "image_packages"
pkg_rows = []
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
                'kind': 'mn' if is_mn else 'ground',
                'country': 'India',
                'group': f'India|pkg_{p.name}',
            }
            row.update(stats)
            pkg_rows.append(row)
        except Exception as e:
            print(f"Skipping package {p.name}: {e}")

pkg_df = pd.DataFrame(pkg_rows)
print(f"Loaded {len(base_df)} global sites + {len(pkg_df)} real Indian image packages")

combined_df = pd.concat([base_df, pkg_df], ignore_index=True)

# 3. Extract spectral band ratios
ratios_df = compute_band_ratios_df(combined_df)

# 4. SAM against reference endmembers
sam = SpectralAngleMapper()
X_bands = combined_df[BAND_MEANS].fillna(combined_df[BAND_MEANS].median()).to_numpy(float)
sam_scores = sam.compute_similarity_scores(X_bands)
sam_df = pd.DataFrame(sam_scores, index=combined_df.index)

# 5. PCA
pca_tool = GeologicalPCA(n_components=4, random_state=42)
pca_features = pca_tool.fit_transform(X_bands, feature_names=BANDS)
pca_df = pd.DataFrame(pca_features, columns=[f"pca_comp_{i+1}" for i in range(4)], index=combined_df.index)

# 6. CEM
target_ore = MINERAL_REFERENCE_SPECTRA["braunite_ore"]
cem_tool = ConstrainedEnergyMinimization(target_spectrum=target_ore)
cem_tool.fit(X_bands)
cem_scores = cem_tool.score(X_bands)
cem_df = pd.DataFrame({"cem_score": cem_scores}, index=combined_df.index)

# 7. Geological features
geo_extractor = GeologicalFeatureExtractor()
geo_df = geo_extractor.extract_geological_features_df(combined_df)

# Meta columns
meta_cols = ["site_id", "name", "lat", "lon", "label", "kind", "country", "group"]
meta_df = combined_df[[c for c in meta_cols if c in combined_df.columns]].copy()

# Raw band statistics
band_stat_cols = [c for c in combined_df.columns if any(c.startswith(f"{b}__") for b in BANDS)]
band_stats_df = combined_df[band_stat_cols].copy()

# Full clean dataframe
full_df = pd.concat([meta_df, band_stats_df, ratios_df, sam_df, pca_df, cem_df, geo_df], axis=1)
full_df = full_df.loc[:, ~full_df.columns.duplicated(keep="last")]

print(f"Full combined dataset shape: {full_df.shape}")
print(f"Labels: Mn={sum(full_df.label==1)}, Non-Mn={sum(full_df.label==0)}")
