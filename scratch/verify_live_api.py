import urllib.request
import json

packages = [
    "jalandhar",
    "ludhiana",
    "railwaytrack",
    "khalda",
    "Mansar_mine_Nagpur",
    "Tirodi_test_package"
]

print(f"{'Package Name':<22} | {'Predicted Status':<22} | {'Prob':<6} | {'Confidence':<10}")
print("-" * 70)

for name in packages:
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/manganese/predict-package",
        data=json.dumps({"package_name": name}).encode(),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        d = json.loads(resp.read().decode())
        print(f"{name:<22} | {d['status']:<22} | {d['calibrated_probability']:<6.2f} | {d['confidence']:<10.2f}")
