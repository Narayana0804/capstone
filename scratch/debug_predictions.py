import pandas as pd
from mn_platform.d6_manganese_ai.train import load_model_bundle

df = pd.read_parquet('data/manganese_ai/dataset.parquet')
ind = df[df.kind == 'india_check']

for mid in ['rf', 'xgb', 'logreg', 'svm', 'cnn', 'ensemble']:
    try:
        bnd = load_model_bundle(mid)
        m = bnd['model']
        cols = bnd['feature_cols']
        X = ind[cols].to_numpy(float)
        if hasattr(m, 'predict_proba'):
            probs = m.predict_proba(X)[:, 1]
        else:
            probs = m.predict(X)
        print(f"\n--- Model: {mid} ---")
        for i, (_, r) in enumerate(ind.iterrows()):
            print(f"  {r['name'][:30]:30s} | true={r.label} | prob={probs[i]:.4f}")
    except Exception as e:
        print(mid, e)
