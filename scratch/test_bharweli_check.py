from mn_platform.d6_manganese_ai.predict import extract_features_from_package, predict_manganese_location, PredictionRequest
from pathlib import Path

# Test Bharweli prediction directly
req = PredictionRequest(lat=21.8480, lon=80.2260, site_name="Bharweli Mine Area", model_id="ensemble")
res = predict_manganese_location(req)
print(f"Bharweli lat/lon test: Status={res.status}, Prob={res.calibrated_probability:.2f}, Verdict={res.verdict}")
