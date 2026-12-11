
import joblib
import numpy as np
from pathlib import Path

ROOT = Path.home() / "/home/ubuntu/Soil_NPK/fyp_env/onnx_export"
BUNDLE_PATH = ROOT / "npk_fold1_deployment_bundle.joblib"

bundle = joblib.load(BUNDLE_PATH)

def inspect(name, obj, depth=0):
    prefix = "  " * depth

    if isinstance(obj, dict):
        print(f"{prefix}{name}: dict ({len(obj)} keys)")
        for key, value in obj.items():
            inspect(str(key), value, depth + 1)

    elif isinstance(obj, (list, tuple)):
        print(f"{prefix}{name}: {type(obj).__name__}, length={len(obj)}")
        if len(obj) <= 20:
            for i, value in enumerate(obj):
                inspect(f"[{i}]", value, depth + 1)

    elif isinstance(obj, np.ndarray):
        print(f"{prefix}{name}: ndarray {obj.shape}, {obj.dtype}")

    elif hasattr(obj, "statistics_"):
        print(f"{prefix}{name}: {type(obj).__name__}")
        print("  statistics_ shape:", np.shape(obj.statistics_))

    elif hasattr(obj, "n_components"):
        print(f"{prefix}{name}: {type(obj).__name__}")
        print("  n_components:", obj.n_components)

    else:
        print(f"{prefix}{name}: {type(obj).__name__} = {repr(obj)[:200]}")

print("=== DEPLOYMENT BUNDLE STRUCTURE ===")
inspect("bundle", bundle)

print("\n=== ONNX FILES ===")
for target in ("n", "p", "k"):
    path = ROOT / f"npk_{target}_fold1.onnx"
    print(path, "EXISTS" if path.exists() else "MISSING")
    if path.exists():
        print("Size:", round(path.stat().st_size / 1e6, 2), "MB")

