from pathlib import Path
import json
import joblib
import numpy as np

bundle_path = Path("npk_fold1_deployment_bundle.joblib")
out = Path("pynq_npk_export")
out.mkdir(exist_ok=True)

print("Loading bundle...")
bundle = joblib.load(bundle_path)
prep = bundle["preprocessing"]

arrays = {}
metadata = {
    "input_mode": bundle.get("input_mode"),
    "chem_columns": list(prep.get("chem_columns", [])),
    "spectral_preprocessing": {
        "snv": bool(bundle["spectral_preprocessing"].get("snv", True)),
        "savgol_window": int(bundle["spectral_preprocessing"].get("savgol_window", 21)),
        "savgol_polyorder": int(bundle["spectral_preprocessing"].get("savgol_polyorder", 2)),
    },
    "targets": {},
    "pls_components": {},
}

def add_scaler(prefix, obj):
    for attr in ("mean_", "scale_", "var_", "statistics_"):
        if hasattr(obj, attr):
            arrays[prefix + "_" + attr.rstrip("_")] = np.asarray(getattr(obj, attr))

# Saved spectral band medians, if present
if "band_medians" in prep:
    arrays["band_medians"] = np.asarray(prep["band_medians"])

for i, scaler in enumerate(prep.get("spectral_scalers", [])):
    add_scaler("spectral_scaler_" + str(i), scaler)

for key in ("chem_imputer", "chem_scaler"):
    obj = prep.get(key)
    if obj is not None:
        add_scaler(key, obj)

for target, model in prep["pls_models"].items():
    metadata["pls_components"][target] = int(model.n_components)
    for attr in ("_x_mean", "_x_std", "x_mean_", "x_std_",
                 "x_rotations_", "x_weights_", "x_loadings_"):
        if hasattr(model, attr):
            arrays["pls_" + target + "_" + attr.strip("_")] = np.asarray(
                getattr(model, attr)
            )
    add_scaler("pls_scaler_" + target, prep["pls_scalers"][target])

for target, info in bundle["targets"].items():
    metadata["targets"][target] = {}
    for key, value in info.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            metadata["targets"][target][key] = value
        elif isinstance(value, (list, tuple)):
            metadata["targets"][target][key] = list(value)

np.savez_compressed(out / "preprocessing_arrays.npz", **arrays)
(out / "metadata.json").write_text(json.dumps(metadata, indent=2))

print("Export complete:", out.resolve())
print("Arrays exported:", len(arrays))
print("Array file MB:", round((out / "preprocessing_arrays.npz").stat().st_size / 1e6, 2))
print("Targets:", list(metadata["targets"]))
