import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

pkg_root = Path('image_packages')
packages = [p for p in pkg_root.iterdir() if (p / 'manifest.json').exists()]

results = []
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
            
    # Calculate key indices
    b02 = bands.get('B02', 0)
    b03 = bands.get('B03', 0)
    b04 = bands.get('B04', 0)
    b08 = bands.get('B08', 0)
    b11 = bands.get('B11', 0)
    b12 = bands.get('B12', 0)
    
    albedo = (b02 + b03 + b04 + b08 + b11 + b12) / 6.0
    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    fe3 = b04 / (b02 + 1e-6)
    dark_oxide = ((b11 - b12) / (b11 + b12 + 1e-6)) * (b04 / (b03 + 1e-6))
    swir_ratio = b11 / (b12 + 1e-6)
    
    results.append({
        'name': p.name,
        'lat': m['centre']['lat'],
        'lon': m['centre']['lon'],
        'albedo': albedo,
        'ndvi': ndvi,
        'fe3_ratio': fe3,
        'dark_oxide': dark_oxide,
        'swir_ratio': swir_ratio,
        'B02': b02,
        'B04': b04,
        'B08': b08,
        'B11': b11,
        'B12': b12,
        'elevation_m': elev,
    })

res_df = pd.DataFrame(results)
print(res_df[['name', 'albedo', 'ndvi', 'fe3_ratio', 'dark_oxide', 'swir_ratio', 'elevation_m']])
