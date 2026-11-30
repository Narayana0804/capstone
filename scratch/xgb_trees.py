import pandas as pd
import numpy as np
from mn_platform.d6_manganese_ai.train import load_model_bundle

bnd = load_model_bundle('xgb')
m = bnd['model']
cols = bnd['feature_cols']

# Print XGBoost booster dump
booster = m.get_booster()
dump = booster.get_dump()
print(f"Total trees in XGBoost: {len(dump)}")
print("\nFirst tree in XGBoost:")
print(dump[0][:500])
