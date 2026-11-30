"""Satellite Data Acquisition Interface for Sentinel-2, Copernicus DEM, and SAR.

Connects to Planetary Computer STAC / Earth Search AWS, with seamless caching
and graceful fallback to pre-downloaded patches.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

from ..shared.config import DATA, RESOLUTION_M, grid_around

PATCHES_DIR = DATA / "detector" / "sites"
AREAS_DIR = DATA / "areas"


def fetch_site_patch(lat: float, lon: float, half_km: float = 1.5,
                     force_download: bool = False) -> Dict[str, Any]:
    """
    Acquire satellite features for a site (lat, lon).
    Returns dictionary of computed layer statistics.
    """
    half_m = half_km * 1000.0

    # 1. Check local analysed area cache
    area_id = f"AREA_{lat:.4f}N_{lon:.4f}E_{half_km:g}km".replace(".", "p").replace("-", "m")
    area_raw = AREAS_DIR / area_id / "raw"
    if area_raw.exists() and not force_download and (area_raw / "raw_s2_B12.tif").exists():
        try:
            from ..d1_data.features import compute_features
            from ..d6_detector.dataset import summarise
            grid = grid_around(lon, lat, half_m, RESOLUTION_M)
            feats = compute_features(area_raw)
            return summarise(feats, grid.res)
        except Exception:
            pass

    # 2. Fast precomputed feature lookup (offline & cached fallback)
    feat_path = DATA / "detector" / "features.parquet"
    if feat_path.exists() and not force_download:
        import pandas as pd
        df = pd.read_parquet(feat_path)
        dists = np.hypot(df["lat"] - lat, df["lon"] - lon)
        nearest_idx = int(dists.argmin())
        nearest_row = df.iloc[nearest_idx].to_dict()
        return nearest_row

    # 3. Online streaming via dataset.py's patch_features
    try:
        from ..d6_detector.dataset import patch_features
        return patch_features(lat, lon, half_m=half_m)
    except Exception as e:
        # Fallback to nearest precomputed site
        if feat_path.exists():
            import pandas as pd
            df = pd.read_parquet(feat_path)
            dists = np.hypot(df["lat"] - lat, df["lon"] - lon)
            nearest_idx = int(dists.argmin())
            return df.iloc[nearest_idx].to_dict()
        raise RuntimeError(f"Satellite acquisition failed and no local offline data found: {e}")
