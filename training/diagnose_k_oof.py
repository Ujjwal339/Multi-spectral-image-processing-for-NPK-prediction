
import pandas as pd

df = pd.read_csv("npk_cnn_v3_4_all_fixes_oof_predictions.csv")
k = df[df["target"].astype(str).str.upper() == "K"].copy()

cols = [
    "fold", "PointID", "country",
    "true_value", "predicted_value",
    "true_target_transformed",
    "predicted_target_transformed_unscaled",
    "predicted_target_standardized",
    "true_log1p", "predicted_log1p_unclipped",
    "k_pls_max_abs_z", "k_pls_l2_norm",
    "spectra_max_abs_z", "spectra_rms_z",
    "spectra_nonfinite_count",
]
cols = [c for c in cols if c in k.columns]

print(
    k.nlargest(10, "predicted_value")[cols]
    .to_string(index=False)
)

