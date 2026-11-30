import pandas as pd
import numpy as np
from mn_platform.d6_manganese_ai.train import load_model_bundle

bnd = load_model_bundle('rf')
m = bnd['model']
cols = bnd['feature_cols']

df = pd.read_parquet('data/manganese_ai/dataset.parquet')
tr = df[df.kind.isin(['mn', 'other', 'ground'])]
tr_pos = tr[tr.label == 1]
tr_neg = tr[tr.label == 0]

ind = df[df.kind == 'india_check']
wg = ind[ind.name.str.contains('Western Ghats')].iloc[0]
jal = ind[ind.name.str.contains('Jalandhar')].iloc[0]
bharweli = ind[ind.name.str.contains('Bharweli')].iloc[0]

# Print feature comparison between Western Ghats, Jalandhar, Bharweli, and Training Pos/Neg means
print("Feature comparison:")
for c in cols:
    val_wg = wg[c]
    val_jal = jal[c]
    val_bh = bharweli[c]
    p_mean = tr_pos[c].mean()
    n_mean = tr_neg[c].mean()
    diff = abs(p_mean - n_mean)
    if diff > 0.05 or 'geo' in c or 'slope' in c or 'rough' in c:
        print(f"{c:25s} | pos={p_mean:8.3f} | neg={n_mean:8.3f} | Bharweli={val_bh:8.3f} | Jal={val_jal:8.3f} | W_Ghats={val_wg:8.3f}")
