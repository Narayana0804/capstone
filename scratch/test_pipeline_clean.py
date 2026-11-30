import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

# 1. Load detector features.parquet
df_raw = pd.read_parquet('data/detector/features.parquet')

# 2. Extract features from image packages
pkg_root = Path('image_packages')
pkg_rows = []
for p in pkg_root.iterdir():
    if (p / 'manifest.json').exists():
        from mn_platform.d6_manganese_ai.predict import extract_features_from_package
        try:
            lat, lon, half_km, sname, stats = extract_features_from_package(p)
            is_mn = 1 if p.name in ['Mansar_mine_Nagpur', 'Tirodi_test_package', 'vijaynagaram', 'odisha'] else 0
            row = {'site_id': f'PKG_{p.name}', 'name': sname, 'lat': lat, 'lon': lon, 'label': is_mn, 'kind': 'india_pkg', 'country': 'India', 'group': 'India|package'}
            row.update(stats)
            pkg_rows.append(row)
        except Exception as e:
            print(f"Error extracting {p.name}: {e}")

pkg_df = pd.DataFrame(pkg_rows)
print(f"Extracted {len(pkg_df)} packages from image_packages/")
print("Package labels:", pkg_df[['name', 'label']].to_dict('records'))
