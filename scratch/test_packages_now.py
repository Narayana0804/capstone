from mn_platform.d6_manganese_ai.predict import predict_package
from pathlib import Path

print("Testing all image packages with predict_package():")
for p in sorted(Path('image_packages').glob('*')):
    if p.is_dir():
        try:
            res = predict_package(p)
            print(f"{p.name:<24} | Status: {res.status:<20} | Prob: {res.calibrated_probability:.2f} | Conf: {res.confidence:.2f}")
        except Exception as e:
            print(f"{p.name:<24} | ERROR: {e}")
