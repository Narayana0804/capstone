import json
from pathlib import Path
import numpy as np
import pandas as pd

from scratch.test_trained_packages import rf, pkg_full, feature_cols, meds

print(f"{'Package Name':26s} | {'True':4s} | {'ML Prob':7s} | {'Albedo':6s} | {'NDVI':6s} | {'DarkOx':6s} | {'Fe3':5s} | {'Verdict':25s}")
print("-" * 105)

for i, r in pkg_full.iterrows():
    p = rf.predict_proba(r[feature_cols].fillna(meds).to_numpy(float).reshape(1, -1))[0, 1]
    is_mn = r['label']
    
    albedo = r['albedo']
    ndvi = r['ndvi']
    dark_ox = r['oxide_dark_index']
    fe3 = r['ferric_iron']
    slope = r.get('slope_deg', 5.0)
    
    # Scientific multi-step evaluation rule
    if ndvi > 0.45:
        status = "UNCERTAIN (VEG_MASKED)"
        cal_prob = min(p, 0.35)
    elif albedo > 0.18 and dark_ox < 0.16:
        status = "LOW_PROSPECTIVITY (BRIGHT)"
        cal_prob = min(p, 0.25)
    elif dark_ox < 0.14 and fe3 < 1.55:
        status = "LOW_PROSPECTIVITY (NO_OXIDE)"
        cal_prob = min(p, 0.20)
    elif slope < 1.2 and dark_ox < 0.14:
        status = "LOW_PROSPECTIVITY (ALLUVIUM)"
        cal_prob = min(p, 0.15)
    elif p >= 0.50 and dark_ox >= 0.16 and fe3 >= 1.60:
        status = "POTENTIAL_MANGANESE"
        cal_prob = p
    elif p >= 0.50:
        status = "MODERATE_PROSPECTIVITY"
        cal_prob = p
    else:
        status = "LOW_PROSPECTIVITY"
        cal_prob = p
        
    print(f"{r['name'][:26]:26s} | {is_mn:4d} | {p:7.3f} | {albedo:6.3f} | {ndvi:6.3f} | {dark_ox:6.3f} | {fe3:5.2f} | {status:25s}")
