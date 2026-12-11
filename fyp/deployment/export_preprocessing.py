import os
import torch
import joblib

checkpoint_path = "FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt"
output_dir = "onnx_export"
os.makedirs(output_dir, exist_ok=True)

print("Loading trusted training checkpoint...")
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

fold = checkpoint["models_by_fold"][0]
preprocessing = fold["preprocessing"]

output_path = os.path.join(
    output_dir, "npk_fold1_preprocessing.joblib"
)

joblib.dump(preprocessing, output_path, compress=3)

print("\nPreprocessing artifact exported:")
print(output_path)
print("\nAvailable preprocessing components:")
for key, value in preprocessing.items():
    print(f"  {key}: {type(value).__name__}")

print("\nDone.")
