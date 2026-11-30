from mn_platform.d6_manganese_ai.predict import extract_features_from_package
from pathlib import Path
import pandas as pd
from mn_platform.d6_manganese_ai.band_ratios import compute_band_ratios_df

for p in sorted(Path('image_packages').glob('*')):
    if p.is_dir():
        lat, lon, rad, name, stats = extract_features_from_package(p)
        rdf = compute_band_ratios_df(pd.DataFrame([stats]))
        dox = rdf['oxide_dark_index'].iloc[0]
        fe3 = rdf['ferric_iron'].iloc[0]
        ndvi = rdf['ndvi'].iloc[0]
        albedo = rdf['albedo'].iloc[0]
        elev = stats.get('elevation_m', 0.0)
        slope = stats.get('slope_deg', 0.0)
        print(f"{p.name:<25} | DarkOx: {dox:.3f} | Fe3: {fe3:.3f} | NDVI: {ndvi:.3f} | Albedo: {albedo:.3f} | Elev: {elev:.0f}m | Slope: {slope:.1f}°")
