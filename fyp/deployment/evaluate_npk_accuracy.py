
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# =====================================================
# RESULTS FROM YOUR TRAINING OUTPUT
# =====================================================

nutrients = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"]

xgb_r2 = [0.768, 0.238, 0.431]
cnn_r2 = [0.840, 0.336, 0.336]

# K with log1p transformation
k_log1p_xgb = 0.534
k_log1p_cnn = 0.546

# XGBoost individual country-fold results
folds = np.arange(1, 6)

fold_n = [0.762, 0.712, 0.825, 0.811, 0.728]
fold_p = [0.046, 0.340, 0.222, 0.225, 0.356]
fold_k = [0.416, 0.387, 0.515, 0.342, 0.497]

# =====================================================
# SAVE NUMERICAL RESULTS
# =====================================================

results = pd.DataFrame({
    "Nutrient": nutrients,
    "XGBoost_R2": xgb_r2,
    "CNN_v3_5_R2": cnn_r2
})

results.loc[len(results)] = [
    "Potassium (K) log1p",
    k_log1p_xgb,
    k_log1p_cnn
]

results.to_csv("npk_training_model_comparison.csv", index=False)

# =====================================================
# FIGURE 1: CNN VS XGBOOST R2
# =====================================================

x = np.arange(len(nutrients))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    xgb_r2,
    width,
    label="XGBoost"
)

bars2 = ax.bar(
    x + width / 2,
    cnn_r2,
    width,
    label="CNN v3.5"
)

ax.set_title("NPK Prediction Performance: CNN vs XGBoost",
             fontsize=15)

ax.set_ylabel("R² Score")
ax.set_xlabel("Nutrient")

ax.set_xticks(x)
ax.set_xticklabels(nutrients)

ax.set_ylim(0, 1.0)
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()
plt.savefig(
    "npk_cnn_vs_xgboost.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =====================================================
# FIGURE 2: XGBOOST COUNTRY FOLD PERFORMANCE
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(folds, fold_n, marker="o", label="Nitrogen (N)")
ax.plot(folds, fold_p, marker="s", label="Phosphorus (P)")
ax.plot(folds, fold_k, marker="^", label="Potassium (K)")

ax.set_title("XGBoost Performance Across Five Country Folds",
             fontsize=15)

ax.set_xlabel("Country Fold")
ax.set_ylabel("R² Score")

ax.set_xticks(folds)
ax.set_ylim(0, 1.0)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    "xgboost_fold_performance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =====================================================
# FIGURE 3: POTASSIUM RAW VS LOG1P
# =====================================================

labels = ["Raw K", "K log1p"]
xgb_k = [0.431, k_log1p_xgb]
cnn_k = [0.336, k_log1p_cnn]

x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(8, 5))

bars1 = ax.bar(
    x - width / 2,
    xgb_k,
    width,
    label="XGBoost"
)

bars2 = ax.bar(
    x + width / 2,
    cnn_k,
    width,
    label="CNN v3.5"
)

ax.set_title("Potassium Prediction: Raw vs Log1p R²",
             fontsize=14)

ax.set_ylabel("R² Score")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 0.8)

ax.legend()
ax.grid(axis="y", alpha=0.3)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()
plt.savefig(
    "potassium_raw_vs_log1p.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =====================================================
# PRINT SUMMARY
# =====================================================

print("\n========== NPK MODEL COMPARISON ==========")

for i, nutrient in enumerate(nutrients):

    winner = (
        "CNN v3.5"
        if cnn_r2[i] > xgb_r2[i]
        else "XGBoost"
    )

    print(
        f"{nutrient}: "
        f"XGBoost R2={xgb_r2[i]:.3f}, "
        f"CNN R2={cnn_r2[i]:.3f}, "
        f"Winner={winner}"
    )

print("\nK log1p:")
print(f"XGBoost: {k_log1p_xgb:.3f}")
print(f"CNN v3.5: {k_log1p_cnn:.3f}")

print("\nGenerated files:")
print("1. npk_model_comparison.csv")
print("2. npk_cnn_vs_xgboost.png")
print("3. xgboost_fold_performance.png")
print("4. potassium_raw_vs_log1p.png")

