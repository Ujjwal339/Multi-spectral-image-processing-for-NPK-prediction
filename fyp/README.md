# Edge-Deployed Multi-Task CNN with FPGA Acceleration for Real-Time Soil Macronutrient Prediction

> **Final-Year Major Project Continuation (`fyp/`)** — extends the Semester 6 Minor Project into a hardened **1D Residual CNN (`v3.5`)**, **ONNX Runtime edge deployment on Raspberry Pi 3**, **PYNQ-Z2 FPGA-assisted spectral preprocessing**, and **multi-platform Streamlit comparison dashboards**.

---

## System Overview & Hardware/Software Partitioning

The system estimates **Nitrogen (N)**, **Phosphorus (P)**, and **Potassium (K)** from Vis-NIR laboratory soil spectra (~4,200 bands, 400–2499.5 nm) and soil chemistry properties across three execution environments:

| Platform | Role | Execution Scope |
|---|---|---|
| **Ubuntu Laptop** | Reference platform | Dataset preparation, CNN/XGBoost training, CPU ONNX inference, reference benchmarks |
| **Raspberry Pi 3 Model B Rev 1.2 (`aarch64`)** | Edge deployment | ONNX Runtime `1.31.0` CPU-side inference via HTTP API (`GET /health`, `POST /predict`) |
| **PYNQ-Z2** | FPGA accelerator | Hardware-assisted **SNV + Savitzky–Golay** spectral preprocessing (AXI DMA / TCP `NPK2`); **ML inference remains CPU-side** |

> **Important architectural notes:**
> - **CNN v3.5** consists of **three independent target-specific 1D Residual CNN models** (`N`, `P`, `K`), not a single jointly trained multi-task network.
> - **PYNQ-Z2 FPGA** accelerates spectral preprocessing (SNV + Savitzky–Golay smoothing & 1st derivative); it does **not** execute the CNN/ONNX model.
> - This continuation covers laboratory/benchmark spectral workflows and multi-platform validation—not live drone deployment.

---

## Dataset & Preprocessing Pipeline

- **Dataset:** LUCAS 2015 (`lucas_npk_clean.csv` merged with `LUCAS2015_Soil_Spectra_EU28`) — **20,396 working merged samples**, ~4,200 spectral bands (~400–2499.5 nm).
- **Validation Strategy:** Country-grouped 5-fold Cross-Validation (`GroupKFold`) with strict pairwise-disjoint country checks (`assert_group_disjoint`) to prevent geographic data leakage.
- **Spectral Preprocessing:**
  1. **Standard Normal Variate (SNV)** — removes multiplicative scatter and baseline shifts.
  2. **Savitzky–Golay Filtering** (`window=21`, `polyorder=2`) — produces smoothed reflectance + 1st derivative stacked into 2 channels (`4200 × 2 = 8400` values/sample).
- **Chemistry & Dimensionality Reduction:**
  - 5 core soil properties (`pH`, `Clay`, `Silt`, `Sand`, `OC`) expanded into **15 engineered chemistry features**.
  - Supervised **PLS** dimensionality reduction: **20** components (N), **25** (P), **25** (K).

---

## Repository Structure (`fyp/`)

```text
fyp/
├── README.md
├── requirements.txt
├── training/                       # Hardened CNN training, validation & baselines
│   ├── train_cnn_v3_5_hardened.py  # Group-CV 1D Residual CNN training script
│   ├── npk_validation.py           # Spectral schema, group-split & permutation helpers
│   ├── compare_oof_models.py       # Paired country-block permutation comparison CLI
│   ├── run_xgb_baseline.py         # XGBoost + PLS comparison baseline
│   ├── diagnose_k_oof.py           # Potassium OOF diagnostics
│   ├── diag.py                     # Checkpoint & model diagnostics
│   ├── ossl_overlap_audit.py       # OSSL/LUCAS overlap audit
│   └── tests/
│       └── test_npk_validation.py  # 10 unit tests for validation safeguards
├── deployment/                     # ONNX export, PYNQ FPGA & Raspberry Pi inference
│   ├── export_npk_onnx.py          # PyTorch -> ONNX export & parity verification
│   ├── export_pynq_artifacts.py    # Export preprocessing arrays & metadata for PYNQ
│   ├── export_preprocessing.py     # Preprocessing artifact exporter
│   ├── export_npk_deployment_bundle.py
│   ├── freeze_manifest.py          # Environment & artifact SHA-256 manifest generator
│   ├── inspect_bundle.py           # Inspect exported joblib deployment bundle
│   ├── fpga_npk_integration.py     # Offline FPGA-assisted NPK inference
│   ├── fpga_npk_live_integration.py# Live TCP/socket FPGA-assisted inference (NPK2)
│   ├── pi_npk_server.py            # Raspberry Pi HTTP inference server (ONNX Runtime)
│   ├── validate_30_fpga.py         # 30-sample FPGA vs CPU parity validation
│   ├── make_pi_sample.py           # Generate Raspberry Pi sample CSV
│   ├── make_validation_set.py      # Generate 30-sample reference validation set
│   └── evaluate_npk_accuracy.py    # Accuracy evaluation & plotting
├── dashboard/                      # Streamlit UIs
│   ├── app.py                      # Ensemble CNN CSV prediction app
│   ├── soil_npk_dashboard.py       # Edge/FPGA soil NPK dashboard
│   ├── soil_npk_dashboard_live_pi.py # Live Raspberry Pi + FPGA comparison dashboard
│   └── .streamlit/config.toml
├── onnx_export/                    # Fold-1 ONNX models (~3.05 MB each) & summary
│   ├── npk_n_fold1.onnx
│   ├── npk_p_fold1.onnx
│   ├── npk_k_fold1.onnx
│   ├── export_summary.txt
│   └── pynq_npk_export/metadata.json
├── results/                        # Benchmarks, model comparisons & 30-sample CSVs
├── manifests/                      # Environment manifests (Ubuntu, Raspberry Pi, PYNQ)
└── data/                           # Validation & sample datasets
```

> **Note on large artifacts:** Trained PyTorch checkpoints (`*.pt`, `*.pkl`), joblib bundles (`*.joblib`, 48.4 MB), and `.npz`/`.tar.gz` archives are excluded via `.gitignore` due to GitHub's 100 MB file limit. Fold-1 ONNX models (`~3.05 MB` each) are included in `onnx_export/`.

---

## Recorded Experimental Results

> Each experiment below has its own dataset split, sample count, and measurement scope; they are reported separately.

### 1. CNN v3.5 Five-Fold Pooled Out-of-Fold (OOF) Results (20,396 samples)

| Nutrient | R² | MAE | RMSE |
|---|---|---|---|
| Nitrogen (N) | **0.839745** | 0.73277 | 1.29541 |
| Phosphorus (P) | 0.335837 | 15.4472 | 22.2071 |
| Potassium (K) | 0.335543 | 76.6890 | 127.0800 |

- Separate `log1p`-transformed Potassium evaluation: `R²(K, log1p) = 0.545675` (not on the same scale as original-target K `R² = 0.335543`).
- Model comparison summary (`results/npk_training_model_comparison.csv`, CNN v3.5 vs XGBoost baseline): N `0.840` vs `0.768`, P `0.336` vs `0.238`, K `0.336` vs `0.431`, K (`log1p`) `0.546` vs `0.534`.

### 2. Separate 30-Sample Evaluation (`results/npk_validation_30_reference.csv`)

| Nutrient | MAE | RMSE | R² |
|---|---|---|---|
| Nitrogen (N) | 0.8737 | 1.2409 | 0.8992 |
| Phosphorus (P) | 15.6178 | 18.7873 | 0.2778 |
| Potassium (K) | 87.2528 | 145.9177 | 0.1165 |

### 3. ONNX Export Verification (`onnx_export/export_summary.txt`, Fold 1)

Exported from `FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt` (Fold 1) via `export_npk_onnx.py`:

| Target | Status | Size | Mean Host Latency | Max Abs Error vs PyTorch |
|---|---|---|---|---|
| N | PASS | 2.906 MB (3,046,687 B) | 1.386 ms | `2.98e-08` |
| P | PASS | 2.913 MB (3,054,367 B) | 1.359 ms | `0.0` |
| K | PASS | 2.913 MB (3,054,568 B) | 1.403 ms | `1.19e-07` |

### 4. PYNQ-Z2 FPGA-Assisted Preprocessing Validation (30-Sample Run)

- **Numerical agreement vs software reference:**
  - Mean abs difference: N `0.0000176`, P `0.0003213`, K `0.0008507`
  - Max difference: N `0.0001239`, P `0.0008319`, K `0.0028098`
- **Timing (30-sample run):**
  - Mean end-to-end: **21.366 ms/sample**
  - Median end-to-end: **18.361 ms/sample**
  - Median board processing: **5.335 ms/sample**

### 5. Raspberry Pi 3 Model B Rev 1.2 Edge Benchmark

- **Median total inference time:** **257.4 ms** (~86 ms per ONNX model)
- **Memory:** Post-load RSS **144.2 MB**, Peak RSS **149,364 KB** (on ~905 MB total / ~583 MiB available RAM)
- **Endpoints:** `GET /health`, `POST /predict` (`fyp/deployment/pi_npk_server.py`)

---

## Quick Start

### 1. Run Validation Unit Tests
```bash
cd fyp/training
python -m unittest discover -s tests -v
python -m py_compile train_cnn_v3_5_hardened.py npk_validation.py compare_oof_models.py
```

### 2. Run Hardened CNN Training
```bash
cd fyp/training
SOIL_NPK_INPUT_MODE=chemistry python train_cnn_v3_5_hardened.py
# Or spectra-only mode:
SOIL_NPK_INPUT_MODE=spectra_only python train_cnn_v3_5_hardened.py
```

### 3. Run Raspberry Pi Server & Live Comparison Dashboard
```bash
# On Raspberry Pi:
python fyp/deployment/pi_npk_server.py

# On host:
streamlit run fyp/dashboard/soil_npk_dashboard_live_pi.py
```
