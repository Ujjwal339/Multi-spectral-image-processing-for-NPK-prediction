#!/usr/bin/env python3
"""
FPGA-assisted Soil NPK inference
--------------------------------
CPU path:
    Raw spectrum -> SNV -> Savitzky-Golay -> scalers -> PLS
    -> chemistry features -> ONNX N/P/K

FPGA-assisted path:
    FPGA SG-smoothed SNV + first derivative -> edge correction
    -> scalers -> PLS -> chemistry features -> ONNX N/P/K

The FPGA preprocessing was performed on the PYNQ-Z2.
This script runs on Ubuntu and uses the saved FPGA validation output.

Outputs:
    npk_prediction_comparison.csv
    npk_latency_benchmark.csv
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

from scipy.signal import savgol_filter


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path("/home/ubuntu/Soil_NPK/fyp_env")
EXPORT = ROOT / "onnx_export"

BUNDLE_FILE = EXPORT / "npk_fold1_deployment_bundle.joblib"

FPGA_CSV = ROOT / "lucas_fpga_validation.csv"
SAMPLE_CSV = ROOT / "pi_soil_sample.csv"

ONNX_FILES = {
    "N": EXPORT / "npk_n_fold1.onnx",
    "P": EXPORT / "npk_p_fold1.onnx",
    "K": EXPORT / "npk_k_fold1.onnx",
}

PREDICTION_FILE = ROOT / "npk_prediction_comparison.csv"
BENCHMARK_FILE = ROOT / "npk_latency_benchmark.csv"

N_BANDS = 4200
SG_WINDOW = 21
SG_POLY = 2
SG_HALF = SG_WINDOW // 2

BENCHMARK_RUNS = 30
WARMUP_RUNS = 3

# ============================================================
# 2. CHECK FILES AND LOAD BUNDLE
# ============================================================

print("\n========== LOADING FILES ==========")

for path in [
    BUNDLE_FILE,
    FPGA_CSV,
    SAMPLE_CSV,
    *ONNX_FILES.values(),
]:
    if not path.is_file():
        raise FileNotFoundError(str(path))

bundle = joblib.load(BUNDLE_FILE)
prep = bundle["preprocessing"]
target_info = bundle["targets"]

print("Bundle:", bundle["version"])
print("Input mode:", bundle["input_mode"])


# ============================================================
# 3. LOAD SAMPLE CHEMISTRY
# ============================================================

print("\n========== LOADING SOIL CHEMISTRY ==========")

sample_df = pd.read_csv(SAMPLE_CSV)

if sample_df.empty:
    raise ValueError("Sample CSV contains no data rows.")


def normalized_name(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


sample_lookup = {
    normalized_name(col): col
    for col in sample_df.columns
}


def get_chemistry_value(name):
    key = normalized_name(name)

    if key not in sample_lookup:
        raise KeyError(
            "Chemistry column '%s' not found in sample CSV. "
            "Available columns: %s"
            % (name, list(sample_df.columns))
        )

    value = pd.to_numeric(
        sample_df.loc[0, sample_lookup[key]],
        errors="coerce"
    )

    if not np.isfinite(value):
        raise ValueError(
            "Invalid chemistry value for %s" % name
        )

    return float(value)


base_chemistry = {
    "pH": get_chemistry_value("pH"),
    "Clay": get_chemistry_value("Clay"),
    "Silt": get_chemistry_value("Silt"),
    "Sand": get_chemistry_value("Sand"),
    "OC": get_chemistry_value("OC"),
}

for name, value in base_chemistry.items():
    print("%s: %.6f" % (name, value))


# ============================================================
# 4. LOAD FPGA VALIDATION OUTPUTS
# ============================================================

print("\n========== LOADING FPGA OUTPUTS ==========")

fpga_df = pd.read_csv(FPGA_CSV)

required_columns = [
    "raw_reflectance",
    "fpga_smooth",
    "fpga_derivative",
]

for col in required_columns:
    if col not in fpga_df.columns:
        raise KeyError("Missing FPGA CSV column: " + col)

if len(fpga_df) != N_BANDS:
    raise ValueError(
        "Expected %d spectral bands; received %d"
        % (N_BANDS, len(fpga_df))
    )

raw_spectrum = fpga_df["raw_reflectance"].to_numpy(
    dtype=np.float32
)

fpga_smooth_raw = fpga_df["fpga_smooth"].to_numpy(
    dtype=np.float64
)

fpga_derivative_raw = fpga_df["fpga_derivative"].to_numpy(
    dtype=np.float64
)

if not np.all(np.isfinite(raw_spectrum)):
    raise ValueError("Raw spectrum contains NaN or infinity.")

print("Spectral bands:", len(raw_spectrum))


# ============================================================
# 5. CPU SPECTRAL PREPROCESSING
# ============================================================

def cpu_spectral_preprocessing(spectrum):
    """
    Reproduce the CPU preprocessing used for the model:
    SNV followed by SG smoothing and first derivative.
    """

    x = np.asarray(spectrum, dtype=np.float64)

    mean = np.mean(x)
    std = np.sqrt(np.mean((x - mean) ** 2))

    snv = (x - mean) / (std + 1e-8)

    smooth = savgol_filter(
        snv,
        SG_WINDOW,
        SG_POLY,
        deriv=0,
        delta=1.0,
        mode="interp",
    )

    derivative = savgol_filter(
        snv,
        SG_WINDOW,
        SG_POLY,
        deriv=1,
        delta=1.0,
        mode="interp",
    )

    return smooth, derivative


# CPU reference channels
cpu_smooth, cpu_derivative = cpu_spectral_preprocessing(
    raw_spectrum
)


# ============================================================
# 6. FPGA EDGE CORRECTION
# ============================================================

# The HLS design outputs zero for the first and last 10 bands.
# SciPy's training preprocessing uses mode="interp".
# Correct these edge values using the CPU reference.

fpga_smooth = fpga_smooth_raw.copy()
fpga_derivative = fpga_derivative_raw.copy()

fpga_smooth[:SG_HALF] = cpu_smooth[:SG_HALF]
fpga_smooth[-SG_HALF:] = cpu_smooth[-SG_HALF:]

fpga_derivative[:SG_HALF] = cpu_derivative[:SG_HALF]
fpga_derivative[-SG_HALF:] = cpu_derivative[-SG_HALF:]


# ============================================================
# 7. APPLY SAVED SPECTRAL SCALERS
# ============================================================

def scale_spectral_channels(smooth, derivative):
    """
    Apply the two saved per-channel StandardScalers.
    """

    smooth_scaled = prep["spectral_scalers"][0].transform(
        np.asarray(smooth, dtype=np.float32).reshape(1, N_BANDS)
    )

    derivative_scaled = prep["spectral_scalers"][1].transform(
        np.asarray(derivative, dtype=np.float32).reshape(1, N_BANDS)
    )

    spectra = np.stack(
        [
            smooth_scaled[0],
            derivative_scaled[0],
        ],
        axis=0,
    )

    return np.asarray(
        spectra[np.newaxis, :, :],
        dtype=np.float32,
    )


# ============================================================
# 8. BUILD CHEMISTRY FEATURES
# ============================================================

def make_chemistry_features(values):
    """
    Feature formulas from the training pipeline.
    """

    ph = values["pH"]
    clay = values["Clay"]
    silt = values["Silt"]
    sand = values["Sand"]
    oc = values["OC"]

    features = {
        "pH": ph,
        "Clay": clay,
        "Silt": silt,
        "Sand": sand,
        "OC": oc,

        "Clay_pH": clay * ph,
        "CEC_proxy": 0.5 * clay + 2.0 * oc,
        "Texture_Index": (clay + silt) / 2.0,
        "P_Buffer_Index": clay * ph,
        "OC_Clay_Ratio": oc / (clay + 1.0),
        "Soil_Reactivity": ph * oc,
        "Clay_OC_Product": clay * oc,
        "Texture_Reactivity": clay + silt,
        "K_Exchangeable_Proxy": clay * ph * 0.1,
        "K_Weathering_Index": sand / (clay + 1.0),
    }

    columns = prep["chem_columns"]

    chem_df = pd.DataFrame(
        [[features[col] for col in columns]],
        columns=columns,
    )

    imputed = prep["chem_imputer"].transform(chem_df)

    scaled = prep["chem_scaler"].transform(imputed)

    return np.asarray(scaled, dtype=np.float32)


chem_scaled = make_chemistry_features(base_chemistry)


# ============================================================
# 9. BUILD PLS AUXILIARY FEATURES
# ============================================================

def make_auxiliary_features(spectra):
    """
    The PLS models use the flattened two-channel spectrum:
    channel 0 followed by channel 1.
    """

    combined = np.concatenate(
        [
            spectra[:, 0, :],
            spectra[:, 1, :],
        ],
        axis=1,
    ).astype(np.float32)

    auxiliary = {}

    for target in ["N", "P", "K"]:

        pls_model = prep["pls_models"][target]
        pls_scaler = prep["pls_scalers"][target]

        scores = pls_model.transform(combined)

        scores_scaled = pls_scaler.transform(scores)

        scores_scaled = np.asarray(
            scores_scaled,
            dtype=np.float32,
        )

        if target == "N":
            auxiliary[target] = scores_scaled

        else:
            auxiliary[target] = np.concatenate(
                [
                    chem_scaled,
                    scores_scaled,
                ],
                axis=1,
            ).astype(np.float32)

    return auxiliary


# ============================================================
# 10. LOAD ONNX MODELS
# ============================================================

print("\n========== LOADING ONNX MODELS ==========")

sessions = {}

for target, path in ONNX_FILES.items():

    sessions[target] = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )

    print(
        "%s model loaded: %s"
        % (target, path.name)
    )


# ============================================================
# 11. ONNX PREDICTION AND INVERSE TRANSFORM
# ============================================================

def inverse_target(target, standardized_prediction):
    """
    Reverse the target standardization and target transform
    stored in the deployment bundle.
    """

    info = target_info[target]

    value = float(np.asarray(standardized_prediction).reshape(-1)[0])

    # K has a bounded standardized inverse output.
    if target == "K":
        clip_range = info.get(
            "k_inverse_transform_clip_standardized"
        )

        if clip_range is not None:
            value = float(
                np.clip(value, clip_range[0], clip_range[1])
            )

    value = (
        value * float(info["target_std"])
        + float(info["target_mean"])
    )

    transform = info["target_transform"]

    if transform == "log1p":
        value = float(np.expm1(value))

    elif transform == "raw":
        pass

    else:
        raise ValueError(
            "Unknown target transform for %s: %s"
            % (target, transform)
        )

    # N and K are nonnegative soil quantities.
    if target in ("N", "K"):
        value = max(0.0, value)

    return value


def run_onnx_prediction(spectra, auxiliary):
    predictions = {}

    for target in ["N", "P", "K"]:

        session = sessions[target]

        result = session.run(
            ["prediction"],
            {
                "spectra": np.asarray(
                    spectra,
                    dtype=np.float32,
                ),
                "auxiliary": np.asarray(
                    auxiliary[target],
                    dtype=np.float32,
                ),
            },
        )[0]

        predictions[target] = inverse_target(
            target,
            result,
        )

    return predictions


# ============================================================
# 12. COMPLETE CPU AND FPGA-ASSISTED PREDICTION
# ============================================================

def run_cpu_pipeline():
    smooth, derivative = cpu_spectral_preprocessing(
        raw_spectrum
    )

    spectra = scale_spectral_channels(
        smooth,
        derivative,
    )

    auxiliary = make_auxiliary_features(spectra)

    return run_onnx_prediction(spectra, auxiliary)


def run_fpga_pipeline():
    # Uses FPGA output channels with corrected boundary values.
    spectra = scale_spectral_channels(
        fpga_smooth,
        fpga_derivative,
    )

    auxiliary = make_auxiliary_features(spectra)

    return run_onnx_prediction(spectra, auxiliary)


# ============================================================
# 13. GENERATE PREDICTIONS
# ============================================================

print("\n========== GENERATING NPK PREDICTIONS ==========")

cpu_predictions = run_cpu_pipeline()
fpga_predictions = run_fpga_pipeline()

print("\nCPU predictions:")
for target in ["N", "P", "K"]:
    print(
        "%s: %.6f"
        % (target, cpu_predictions[target])
    )

print("\nFPGA-assisted predictions:")
for target in ["N", "P", "K"]:
    print(
        "%s: %.6f"
        % (target, fpga_predictions[target])
    )


# ============================================================
# 14. SAVE PREDICTION COMPARISON
# ============================================================

prediction_rows = []

for target in ["N", "P", "K"]:

    cpu_value = cpu_predictions[target]
    fpga_value = fpga_predictions[target]

    absolute_difference = abs(fpga_value - cpu_value)

    relative_difference = (
        absolute_difference / abs(cpu_value) * 100.0
        if abs(cpu_value) > 1e-12
        else np.nan
    )

    prediction_rows.append({
        "target": target,
        "cpu_prediction": cpu_value,
        "fpga_assisted_prediction": fpga_value,
        "absolute_difference": absolute_difference,
        "relative_difference_percent": relative_difference,
    })

prediction_df = pd.DataFrame(prediction_rows)

prediction_df.to_csv(
    PREDICTION_FILE,
    index=False,
)

print("\nPrediction comparison:")
print(prediction_df.to_string(index=False))

print("\nSaved predictions:")
print(PREDICTION_FILE)


# ============================================================
# 15. LATENCY BENCHMARK
# ============================================================

print("\n========== LATENCY BENCHMARK ==========")

print("Warm-up runs:", WARMUP_RUNS)

for _ in range(WARMUP_RUNS):
    run_cpu_pipeline()
    run_fpga_pipeline()


cpu_times = []
fpga_times = []

for i in range(BENCHMARK_RUNS):

    # CPU: preprocessing + scalers + PLS + ONNX inference
    start = time.perf_counter()
    run_cpu_pipeline()
    cpu_ms = (time.perf_counter() - start) * 1000.0
    cpu_times.append(cpu_ms)

    # FPGA-assisted: saved FPGA outputs + edge correction
    # already applied + scalers + PLS + ONNX inference.
    start = time.perf_counter()
    run_fpga_pipeline()
    fpga_ms = (time.perf_counter() - start) * 1000.0
    fpga_times.append(fpga_ms)

    print(
        "Run %02d/%02d | CPU %.4f ms | FPGA-assisted %.4f ms"
        % (i + 1, BENCHMARK_RUNS, cpu_ms, fpga_ms)
    )


# ============================================================
# 16. SAVE BENCHMARK RESULTS
# ============================================================

cpu_times = np.asarray(cpu_times)
fpga_times = np.asarray(fpga_times)

cpu_median = float(np.median(cpu_times))
fpga_median = float(np.median(fpga_times))

cpu_p95 = float(np.percentile(cpu_times, 95))
fpga_p95 = float(np.percentile(fpga_times, 95))

speedup = (
    cpu_median / fpga_median
    if fpga_median > 0
    else np.nan
)

benchmark_df = pd.DataFrame({
    "run": np.arange(1, BENCHMARK_RUNS + 1),
    "cpu_pipeline_ms": cpu_times,
    "fpga_assisted_postprocessing_and_inference_ms": fpga_times,
})

benchmark_df.to_csv(
    BENCHMARK_FILE,
    index=False,
)

print("\n========== BENCHMARK SUMMARY ==========")

print("\nCPU pipeline")
print("Median: %.4f ms" % cpu_median)
print("P95:    %.4f ms" % cpu_p95)

print("\nFPGA-assisted postprocessing + inference")
print("Median: %.4f ms" % fpga_median)
print("P95:    %.4f ms" % fpga_p95)

print("\nPostprocessing/inference speed ratio: %.3fx" % speedup)

print("\nSaved benchmark:")
print(BENCHMARK_FILE)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n============================================")
print("FPGA-ASSISTED NPK INFERENCE COMPLETED")
print("============================================")

print("CPU vs FPGA-assisted predictions:")
print(PREDICTION_FILE)

print("30-run latency measurements:")
print(BENCHMARK_FILE)

print("\nIMPORTANT:")
print(
    "The FPGA-assisted Ubuntu timing starts from the saved FPGA "
    "output channels. It excludes PYNQ DMA, FPGA execution, and "
    "transfer of FPGA outputs to Ubuntu."
)
print(
    "Use the separate PYNQ benchmark for FPGA preprocessing "
    "latency. Do not report this script's timing ratio as a "
    "full end-to-end FPGA speedup."
)
