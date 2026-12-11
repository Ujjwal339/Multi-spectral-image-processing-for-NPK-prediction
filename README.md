# Development and Validation of a Multi-Platform Soil NPK Prediction System Using Spectral Processing and Machine Learning

> **Project-I (EC4202) — Final-Year Project** | Department of Electronics and Communication Engineering, **IIIT Senapati, Manipur** (November 2026)  
> **Authors:** Ujjwal Kumar (`230104028`) & Atul Yadav (`230102041`) | **Supervisor:** Dr. D. Neelamegam  
> *Earlier Semester 6 Minor Project (XGBoost + Ordinary Kriging + GeoTIFF UI) is preserved in [`minor_project/`](./minor_project/README.md).*

---

## Overview

Conventional laboratory soil nutrient testing is accurate but slow, costly, and requires physical sample collection. This project develops and validates an end-to-end, **multi-platform soil macronutrient prediction system** for **Nitrogen (N)**, **Phosphorus (P)**, and **Potassium (K)** using Vis-NIR soil reflectance spectra (4,200 bands across ~400–2499.5 nm) and auxiliary soil chemistry properties (`pH`, `Clay`, `Silt`, `Sand`, `OC`) from the **LUCAS 2015** dataset.

The system integrates:
1. **Primary ML Research Pipeline:** Three independent target-specific **1D Residual CNNs (`v3.5`)** evaluated with country-grouped 5-fold cross-validation (`GroupKFold`), compared against an **XGBoost + PLS** baseline.
2. **PYNQ-Z2 FPGA Acceleration:** Hardware-accelerated **Standard Normal Variate (SNV)** + **Savitzky–Golay** spectral preprocessing via AXI DMA (`10 MHz`, `213/220` DSP48E1 slices = `96.82%`), communicating with the Ubuntu host over TCP (`NPK2` protocol). **ML inference remains CPU-side.**
3. **Raspberry Pi 3 Edge Deployment:** Deployment-oriented **ONNX Runtime (`1.31.0`)** inference pipeline on **Raspberry Pi 3 Model B Rev 1.2 (`aarch64`)** exposed over HTTP (`GET /health`, `POST /predict`).
4. **Interactive Streamlit Dashboard:** 7-tab monitoring, cross-platform validation, and live inference UI (`dashboard/soil_npk_dashboard_live_pi.py`).

---

## System Architecture & Hardware/Software Partitioning

```mermaid
flowchart TD
    A["LUCAS 2015 Working Dataset<br/>20,396 Samples · 4,200 Bands (400–2499.5 nm)"] --> B["Spectral Preprocessing<br/>SNV + Savitzky–Golay (window=21, order=2)"]
    A --> C["Chemistry Feature Engineering<br/>5 Base → 15 Standardised Features"]

    B --> D1["Software Path (Ubuntu / Pi CPU)"]
    B --> D2["PYNQ-Z2 FPGA Path (AXI DMA + TCP NPK2)<br/>Smoothed + 1st Derivative + Host Edge Correction"]

    D1 --> E["Combined 8,400-Value Spectrum<br/>[Smoothed (4,200) | 1st Derivative (4,200)]"]
    D2 --> E

    E --> F["Target-Specific PLS<br/>N: 20 · P: 25 · K: 25 Components"]
    F --> G["Feature Fusion<br/>N: 35 · P: 40 · K: 40 Features"]
    C --> G

    G --> H["Target-Specific Models<br/>CNN v3.5 (Research) / ONNX (Deployment)"]
    H --> I["Ubuntu CPU · Raspberry Pi 3 · FPGA-Assisted"]
    I --> J["Streamlit Dashboard & Cross-Platform Validation"]
```

### Platform Responsibilities

| Platform | Role | Execution Scope |
|---|---|---|
| **Ubuntu Laptop** | Reference platform | Dataset prep, CNN/XGBoost training, CPU ONNX inference, FPGA host integration, dashboard |
| **Raspberry Pi 3 Model B Rev 1.2 (`aarch64`)** | Edge deployment | CPU-side preprocessing, PLS, 15 chemistry features, ONNX Runtime `1.31.0` HTTP server (`GET /health`, `POST /predict`) |
| **PYNQ-Z2 (Zynq-7000 SoC)** | FPGA accelerator | Hardware **SNV + Savitzky–Golay** preprocessing IP via AXI DMA (`10 MHz`); **ML inference remains CPU-side** |

> **Scope clarification:** The current system is a laptop-ready and multi-platform benchmark/validation workflow. Direct UAV/drone onboard deployment is outside the current implementation and noted as future work.

---

## Dataset, Preprocessing & Feature Engineering

### 1. Working Dataset (`LUCAS 2015`)
- **Working merged samples:** **20,396** (merged via `PointID` from `lucas_npk_clean.csv` and `LUCAS2015_Soil_Spectra_EU28`; repeated scans sharing a `PointID` are averaged wavelength-by-wavelength).
- **Spectral input:** **4,200** reflectance bands (~400–2499.5 nm).
- **Validation:** 5-fold **country-grouped cross-validation** (`GroupKFold`) with strict pairwise-disjoint country verification (`training/npk_validation.py`) to prevent geographic data leakage.

### 2. Spectral Preprocessing (`SNV + Savitzky–Golay`)
1. **Standard Normal Variate (SNV):** Centers and scales each individual spectrum to remove multiplicative scatter and baseline shifts: `x_SNV = (x - mean(x)) / std(x)`.
2. **Savitzky–Golay Filtering (`window=21`, `polyorder=2`):**
   - **Channel 1 (`SG0`):** Smoothed SNV spectrum (`4,200` values).
   - **Channel 2 (`SG1`):** First derivative (`4,200` values).
   - Stacked into an **8,400-value** representation (`[X_smooth, X_derivative]`).

![Spectral Preprocessing Example](docs/figures/spectral_preprocessing_example.png)

### 3. Chemistry Feature Engineering & PLS Reduction
- **5 Base Properties:** `pH`, `Clay`, `Silt`, `Sand`, `OC` (Organic Carbon).
- **10 Derived Features (15 total):** `Clay_pH`, `CEC_proxy`, `Texture_Index`, `P_Buffer_Index`, `OC_Clay_Ratio`, `Soil_Reactivity`, `Clay_OC_Product`, `Texture_Reactivity`, `K_Exchangeable_Proxy`, `K_Weathering_Index`.
- **Target-Specific PLS + Feature Fusion:**

| Target | Chemistry Features | PLS Components | Total Input Features |
|---|---|---|---|
| **Nitrogen (N)** | 15 | 20 | **35** |
| **Phosphorus (P)** | 15 | 25 | **40** |
| **Potassium (K)** | 15 | 25 | **40** |

---

## Experimental Results

> **Important:** Each experiment below has its own dataset split, sample count, and measurement scope; they are reported separately.

### 1. CNN v3.5 Five-Fold Pooled Out-of-Fold (OOF) Results (`20,396` samples)

**CNN v3.5** trains **three independent target-specific 1D Residual CNNs** (`N`, `P`, `K`) rather than a single shared multi-task network:

| Nutrient | R² | MAE | RMSE |
|---|---|---|---|
| **Nitrogen (N)** | **0.839745** | 0.73277 | 1.29541 |
| **Phosphorus (P)** | 0.335837 | 15.4472 | 22.2071 |
| **Potassium (K)** | 0.335543 | 76.6890 | 127.0800 |

- Separate `log1p`-transformed Potassium evaluation: **`R²(K, log1p) = 0.545675`** (reported independently, not on the original-target K scale).
- **CNN v3.5 vs XGBoost Baseline (`results/npk_training_model_comparison.csv`):**

![CNN v3.5 vs XGBoost R² Comparison](docs/figures/cnn_v35_r2_comparison.png)

### 2. Separate 30-Sample Deployment Validation (`results/npk_validation_30_reference.csv`)

| Nutrient | MAE | RMSE | R² |
|---|---|---|---|
| **Nitrogen (N)** | 0.8737 | 1.2409 | **0.8992** |
| **Phosphorus (P)** | 15.6178 | 18.7873 | 0.2778 |
| **Potassium (K)** | 87.2528 | 145.9177 | 0.1165 |

### 3. ONNX Export Verification (`onnx_export/export_summary.txt`, Fold 1)

| Target | Status | File Size | Mean Host Latency | Max Abs Error vs PyTorch |
|---|---|---|---|---|
| **N** (`npk_n_fold1.onnx`) | PASS | 2.906 MB (3,046,687 B) | 1.386 ms | `2.98e-08` |
| **P** (`npk_p_fold1.onnx`) | PASS | 2.913 MB (3,054,367 B) | 1.359 ms | `0.0` |
| **K** (`npk_k_fold1.onnx`) | PASS | 2.913 MB (3,054,568 B) | 1.403 ms | `1.19e-07` |

### 4. PYNQ-Z2 FPGA-Assisted Preprocessing & Hardware Utilisation

```mermaid
sequenceDiagram
    participant Host as Ubuntu Host
    participant TCP as PYNQ-Z2 TCP Server (NPK2)
    participant DMA as AXI DMA (In / Out)
    participant IP as snv_sg_filter IP (10 MHz)

    Host->>TCP: Send 4,200 float32 raw spectrum
    TCP->>DMA: Transfer input stream (axi_dma_in)
    DMA->>IP: SNV + Savitzky–Golay (window=21, order=2)
    IP->>DMA: Return smoothed (axi_dma_snv) & 1st deriv (axi_dma_sg1)
    DMA->>TCP: 24-byte timing header + 2 × 4,200 float32
    TCP->>Host: NPK2 response
    Note over Host: Edge correction (first/last 10 bands) + PLS + Chemistry + ONNX CPU inference
```

- **FPGA Resource Utilisation (`10 MHz` clock, `xc7z020clg400-1`):** **`213 / 220` DSP48E1 slices (`96.82%` / `97%`)**, `LUT 36%`, `LUTRAM 6%`, `FF 14%`, `BRAM 25%`, `BUFG 3%`, `WNS = 25.499 ns`, `TNS = 0 ns`, Total On-Chip Power `1.445 W`.
- **Vitis HLS CSim Verification (`snv_sg_filter`):** `ch0 (smooth)` max error `6.343e-07`, `ch1 (SG1)` max error `2.598e-08` (`TESTBENCH PASSED`).
- **30-Sample Numerical Parity vs Software Reference:**
  - Mean absolute difference: N **`0.0000176`**, P **`0.0003213`**, K **`0.0008507`**
  - Maximum difference: N **`0.0001239`**, P **`0.0008319`**, K **`0.0028098`**
- **FPGA-Assisted Timing (30/30 samples completed):**
  - Median FPGA board processing: **`5.335 ms/sample`**
  - Median end-to-end: **`18.361 ms/sample`** (mean **`21.366 ms/sample`**)

![PYNQ-Z2 FPGA Hardware Block Design](docs/figures/fpga/fpga_hardware_block_design.png)

![Vivado Post-Implementation Resource Utilisation & Power](docs/figures/fpga/fpga_resource_utilisation.png)

| Vitis HLS CSim Verification | Vitis HLS QoR & Latency | Vivado Address Editor |
|---|---|---|
| ![HLS CSim](docs/figures/fpga/hls_csim_pass.png) | ![HLS QoR](docs/figures/fpga/hls_qor_timing.png) | ![Address Editor](docs/figures/fpga/vivado_address_editor.png) |

> Full Vivado block design PDF: [`docs/fpga/design_1.pdf`](./docs/fpga/design_1.pdf) (additional Vivado/HLS logs in [`docs/figures/fpga/`](./docs/figures/fpga/)).

### 5. Cross-Platform Execution Time & Agreement

| Platform & Measurement | Batch Time (30 samples) | Per-Sample Time |
|---|---|---|
| **Ubuntu CPU** (30-sample batch) | 63.962 ms | **2.132 ms** |
| **PYNQ-Z2 FPGA-assisted** (30-sample run) | — | **18.361 ms** (median end-to-end) / **5.335 ms** (board) |
| **Raspberry Pi 3** (30-sample batch) | 3,668.077 ms | **122.269 ms** |
| **Raspberry Pi 3** (single HTTP request) | — | **981.551 ms** (median total benchmark: `257.4 ms`) |

- **Raspberry Pi 3 Memory Footprint:** Post-load RSS **`144.2 MB`**, Peak RSS **`149,364 KB`** (on ~905 MB total / ~583 MiB available RAM).
- **Single-Sample Agreement (Pi vs Ubuntu CPU, sample 0):** Abs diff `5.21e-8` (N), `3.55e-15` (P), `1.42e-14` (K).

![Platform Latency Comparison](docs/figures/platform_latency_comparison.png)

![30-Sample Cross-Platform Parity](docs/figures/fpga_vs_cpu_parity.png)

---

## Repository Structure

```text
Multi-spectral-image-processing-for-NPK-prediction/
├── README.md
├── requirements.txt
├── training/                       # Hardened CNN v3.5, validation & XGBoost baseline
│   ├── train_cnn_v3_5_hardened.py
│   ├── npk_validation.py           # Spectral schema, group-split & permutation helpers
│   ├── compare_oof_models.py       # Paired country-block sign-flip permutation CLI
│   ├── run_xgb_baseline.py
│   ├── diagnose_k_oof.py / diag.py / ossl_overlap_audit.py
│   └── tests/test_npk_validation.py # 10 unit tests
├── deployment/                     # ONNX export, PYNQ FPGA & Raspberry Pi HTTP server
│   ├── export_npk_onnx.py / export_pynq_artifacts.py / export_preprocessing.py
│   ├── export_npk_deployment_bundle.py / freeze_manifest.py / inspect_bundle.py
│   ├── fpga_npk_integration.py / fpga_npk_live_integration.py
│   ├── pi_npk_server.py            # HTTP API (GET /health, POST /predict)
│   ├── validate_30_fpga.py / make_pi_sample.py / make_validation_set.py
│   └── evaluate_npk_accuracy.py
├── dashboard/                      # Streamlit + Plotly dashboards (7 tabs)
│   ├── soil_npk_dashboard_live_pi.py
│   ├── soil_npk_dashboard.py
│   ├── app.py
│   └── .streamlit/config.toml
├── onnx_export/                    # Fold-1 ONNX models (~3.05 MB each) & export summary
├── results/                        # Benchmarks, model comparisons & 30-sample CSVs
├── manifests/                      # Environment & SHA-256 manifests (Ubuntu, Pi, PYNQ)
├── data/                           # Validation & sample CSVs
├── docs/
│   ├── figures/                    # Generated README charts & Vivado/HLS FPGA screenshots
│   └── fpga/design_1.pdf           # Vivado PYNQ-Z2 block design schematic
└── minor_project/                  # Earlier Semester 6 Minor Project (XGBoost + Kriging)
```

> **Note on large artifacts:** Trained PyTorch checkpoints (`*.pt`, `*.pkl`), joblib bundles (`*.joblib`, 48.4 MB), and `.npz`/`.tar.gz` archives are excluded via `.gitignore` due to GitHub's 100 MB limit. Fold-1 ONNX models (`~3.05 MB` each) are included in `onnx_export/`.

---

## Quick Start

### 1. Install Dependencies & Run Unit Tests
```bash
pip install -r requirements.txt
cd training
python -m unittest discover -s tests -v
python -m py_compile train_cnn_v3_5_hardened.py npk_validation.py compare_oof_models.py
```

### 2. Train Hardened CNN v3.5
```bash
cd training
SOIL_NPK_INPUT_MODE=chemistry python train_cnn_v3_5_hardened.py
# Or spectra-only mode:
SOIL_NPK_INPUT_MODE=spectra_only python train_cnn_v3_5_hardened.py
```

### 3. Run Raspberry Pi Server & Live Dashboard
```bash
# On Raspberry Pi 3:
python deployment/pi_npk_server.py

# On Ubuntu host:
streamlit run dashboard/soil_npk_dashboard_live_pi.py
```

---

## License

This project is licensed under the [MIT License](./LICENSE).
