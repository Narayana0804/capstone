import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

pkg_root = Path('image_packages')
packages = [p for p in pkg_root.iterdir() if (p / 'manifest.json').exists()]

rows = []
for p in sorted(packages):
    m = json.loads((p / 'manifest.json').read_text())
    band_files = {f['band']: p / f['file'] for f in m.get('files', []) if 'band' in f and 'file' in f}
    
    bands = {}
    for b in ['B02', 'B03', 'B04', 'B05', 'B08', 'B11', 'B12']:
        fp = band_files.get(b)
        if fp and fp.exists():
            with rasterio.open(fp) as src:
                arr = src.read(1).astype('float32')
                if np.nanmax(arr) > 100:
                    arr = arr / 10000.0
                bands[b] = float(np.nanmean(arr))
                
    dem_fp = band_files.get('DEM')
    elev = None
    if dem_fp and dem_fp.exists():
        with rasterio.open(dem_fp) as src:
            elev = float(np.nanmean(src.read(1).astype('float32')))
            
    b02, b03, b04, b05, b08, b11, b12 = [bands.get(k, 0.1) for k in ['B02', 'B03', 'B04', 'B05', 'B08', 'B11', 'B12']]
    
    albedo = (b02 + b03 + b04 + b08 + b11 + b12) / 6.0
    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    fe3 = b04 / (b02 + 1e-6)
    fe2 = (b12 / (b08 + 1e-6)) + (b03 / (b04 + 1e-6))
    clay = b11 / (b12 + 1e-6)
    # Dark oxide index: visible/SWIR slope * Fe3+
    dark_oxide = ((b11 - b12) / (b11 + b12 + 1e-6)) * (b04 / (b03 + 1e-6))
    
    # Braunite reference spectrum
    ref_braunite = np.array([0.060, 0.085, 0.100, 0.136, 0.237, 0.230, 0.166])
    curr_vec = np.array([b02, b03, b04, b05, b08, b11, b12])
    cos_theta = np.dot(curr_vec, ref_braunite) / (np.linalg.norm(curr_vec) * np.linalg.norm(ref_braunite))
    sam_angle = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))
    euclid_dist = np.linalg.norm(curr_vec - ref_braunite)
    
    # Is it known manganese deposit?
    is_mn = 1 if p.name in ['Mansar_mine_Nagpur', 'Tirodi_test_package', 'vijaynagaram', 'odisha'] else 0
    
    rows.append({
        'name': p.name,
        'is_mn': is_mn,
        'albedo': albedo,
        'ndvi': ndvi,
        'fe3': fe3,
        'dark_oxide': dark_oxide,
        'clay': clay,
        'sam_angle': sam_angle,
        'euclid_dist': euclid_dist,
        'elev': elev,
    })

df = pd.DataFrame(rows)
print("Known Manganese Packages vs Non-Manganese Packages:")
print(df.to_string())
