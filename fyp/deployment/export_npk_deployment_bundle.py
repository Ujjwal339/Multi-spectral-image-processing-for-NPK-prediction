import os
import torch
import joblib

checkpoint_path = "FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt"
output_path = "onnx_export/npk_fold1_deployment_bundle.joblib"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

fold = checkpoint["models_by_fold"][0]

bundle = {
    "version": checkpoint.get("version"),
    "input_mode": checkpoint.get("input_mode"),
    "band_cols": checkpoint["band_cols"],
    "spectral_preprocessing": checkpoint["spectral_preprocessing"],
    "pls_components": checkpoint["pls_components"],
    "p_target_transform": checkpoint.get("p_target_transform", "raw"),
    "preprocessing": fold["preprocessing"],
    "targets": {},
}

for target in ("N", "P", "K"):
    model = fold["models"][target]
    bundle["targets"][target] = {
        "target_mean": float(model["target_mean"]),
        "target_std": float(model["target_std"]),
        "target_transform": model["target_transform"],
        "k_output_bounded": bool(model.get("k_output_bounded", False)),
        "k_inverse_transform_clip_standardized":
            model.get("k_inverse_transform_clip_standardized"),
    }

os.makedirs(os.path.dirname(output_path), exist_ok=True)
joblib.dump(bundle, output_path, compress=3)

print("Deployment bundle saved:", output_path)
for target, values in bundle["targets"].items():
    print(
        f"{target}: transform={values['target_transform']}, "
        f"mean={values['target_mean']:.6f}, "
        f"std={values['target_std']:.6f}"
    )
