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

The FPGA preprocessing runs live on the PYNQ-Z2 over TCP.
This script separately times TCP send/response, host preprocessing, PLS, and ONNX inference.

Outputs:
    npk_prediction_comparison.csv
    npk_latency_benchmark.csv
    npk_stage_latency_benchmark.csv
"""

import time
import socket
import struct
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
STAGE_BENCHMARK_FILE = ROOT / "npk_stage_latency_benchmark.csv"

N_BANDS = 4200
SG_WINDOW = 21
SG_POLY = 2
SG_HALF = SG_WINDOW // 2

BENCHMARK_RUNS = 30
WARMUP_RUNS = 3

FPGA_HOST = "192.168.2.99"
FPGA_PORT = 5001
SOCKET_TIMEOUT = 30.0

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
# 4. LOAD RAW SPECTRUM AND CONNECT TO LIVE PYNQ-Z2
# ============================================================

print("\n========== LOADING RAW SPECTRUM ==========")

fpga_df = pd.read_csv(FPGA_CSV)

if "raw_reflectance" not in fpga_df.columns:
    raise KeyError("Missing raw_reflectance column in FPGA validation CSV.")

if len(fpga_df) != N_BANDS:
    raise ValueError(
        "Expected %d spectral bands; received %d"
        % (N_BANDS, len(fpga_df))
    )

raw_spectrum = fpga_df["raw_reflectance"].to_numpy(dtype=np.float32)

if not np.all(np.isfinite(raw_spectrum)):
    raise ValueError("Raw spectrum contains NaN or infinity.")

print("Spectral bands:", len(raw_spectrum))
print("Connecting to PYNQ-Z2 at %s:%d ..." % (FPGA_HOST, FPGA_PORT))

fpga_socket = socket.create_connection(
    (FPGA_HOST, FPGA_PORT),
    timeout=SOCKET_TIMEOUT
)
fpga_socket.settimeout(SOCKET_TIMEOUT)
print("Connected to live FPGA server.")


def recv_exact(sock, size):
    chunks = []
    received = 0
    while received < size:
        chunk = sock.recv(size - received)
        if not chunk:
            raise ConnectionError("PYNQ server closed the connection.")
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks)


# Protocol v2 response: 4-byte magic + five uint32 microsecond timings.
# Timing fields: input_dma_wait, ip_start_to_done, output_dma_wait,
# board_total, output_copy. They are board-side intervals, not all additive
# (input DMA and IP execution overlap).
FPGA_RESPONSE_HEADER_BYTES = 24
FPGA_RESPONSE_MAGIC = b"NPK2"


def request_fpga_preprocessing(spectrum, timings=None):
    """Send one spectrum; receive board timing header and two float32 channels."""
    spectrum = np.asarray(spectrum, dtype=np.float32).reshape(-1)
    if spectrum.size != N_BANDS:
        raise ValueError("FPGA input must contain exactly 4200 bands.")

    payload = np.ascontiguousarray(spectrum).tobytes()
    t0 = time.perf_counter()
    fpga_socket.sendall(payload)
    t1 = time.perf_counter()

    header = recv_exact(fpga_socket, FPGA_RESPONSE_HEADER_BYTES)
    t_header = time.perf_counter()
    magic, in_dma_us, ip_done_us, out_dma_us, board_total_us, copy_us = struct.unpack("!4sIIIII", header)
    if magic != FPGA_RESPONSE_MAGIC:
        raise RuntimeError("Unexpected PYNQ response protocol. Expected NPK2; restart the matching v2 server.")

    response = recv_exact(fpga_socket, 2 * N_BANDS * 4)
    t2 = time.perf_counter()
    output = np.frombuffer(response, dtype=np.float32).copy()
    t3 = time.perf_counter()

    if timings is not None:
        timings["tcp_send_ms"] = (t1 - t0) * 1000.0
        timings["fpga_response_wait_ms"] = (t2 - t1) * 1000.0
        timings["response_header_wait_ms"] = (t_header - t1) * 1000.0
        timings["output_decode_ms"] = (t3 - t2) * 1000.0
        timings["fpga_request_response_ms"] = (t3 - t0) * 1000.0
        timings["board_input_dma_wait_ms"] = in_dma_us / 1000.0
        timings["board_ip_start_to_done_ms"] = ip_done_us / 1000.0
        timings["board_output_dma_wait_ms"] = out_dma_us / 1000.0
        timings["board_total_ms"] = board_total_us / 1000.0
        timings["board_output_copy_ms"] = copy_us / 1000.0

    return output[:N_BANDS], output[N_BANDS:]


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


def run_onnx_prediction(spectra, auxiliary, timings=None):
    predictions = {}
    onnx_start = time.perf_counter()
    per_model_ms = {}

    for target in ["N", "P", "K"]:
        session = sessions[target]
        model_start = time.perf_counter()
        result = session.run(
            ["prediction"],
            {
                "spectra": np.asarray(spectra, dtype=np.float32),
                "auxiliary": np.asarray(auxiliary[target], dtype=np.float32),
            },
        )[0]
        predictions[target] = inverse_target(target, result)
        per_model_ms[target] = (time.perf_counter() - model_start) * 1000.0

    if timings is not None:
        timings["onnx_total_ms"] = (time.perf_counter() - onnx_start) * 1000.0
        timings["onnx_n_ms"] = per_model_ms["N"]
        timings["onnx_p_ms"] = per_model_ms["P"]
        timings["onnx_k_ms"] = per_model_ms["K"]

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


def run_fpga_pipeline(return_timings=False):
    """Run live FPGA path and optionally return per-stage timings."""
    timings = {}
    total_start = time.perf_counter()

    # Live Ubuntu -> PYNQ DMA/FPGA -> Ubuntu request/response.
    smooth, derivative = request_fpga_preprocessing(raw_spectrum, timings)

    # CPU edge correction for the first and last 10 bands.
    stage_start = time.perf_counter()
    smooth[:SG_HALF] = cpu_smooth[:SG_HALF]
    smooth[-SG_HALF:] = cpu_smooth[-SG_HALF:]
    derivative[:SG_HALF] = cpu_derivative[:SG_HALF]
    derivative[-SG_HALF:] = cpu_derivative[-SG_HALF:]
    timings["edge_correction_ms"] = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    spectra = scale_spectral_channels(smooth, derivative)
    timings["spectral_scaling_ms"] = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    auxiliary = make_auxiliary_features(spectra)
    timings["pls_auxiliary_ms"] = (time.perf_counter() - stage_start) * 1000.0

    predictions = run_onnx_prediction(spectra, auxiliary, timings)
    timings["host_postprocessing_ms"] = (
        timings["edge_correction_ms"]
        + timings["spectral_scaling_ms"]
        + timings["pls_auxiliary_ms"]
    )
    timings["host_after_fpga_ms"] = (
        timings["output_decode_ms"]
        + timings["edge_correction_ms"]
        + timings["spectral_scaling_ms"]
        + timings["pls_auxiliary_ms"]
        + timings["onnx_total_ms"]
    )
    timings["measured_end_to_end_ms"] = (time.perf_counter() - total_start) * 1000.0

    if return_timings:
        return predictions, timings
    return predictions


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
# 15. LATENCY BENCHMARK WITH STAGE BREAKDOWN
# ============================================================

print("\n========== LATENCY BENCHMARK ==========")
print("Warm-up runs:", WARMUP_RUNS)

for _ in range(WARMUP_RUNS):
    run_cpu_pipeline()
    run_fpga_pipeline(return_timings=True)

cpu_times = []
fpga_times = []
stage_rows = []

for i in range(BENCHMARK_RUNS):
    # CPU: preprocessing + scalers + PLS + ONNX inference
    start = time.perf_counter()
    run_cpu_pipeline()
    cpu_ms = (time.perf_counter() - start) * 1000.0
    cpu_times.append(cpu_ms)

    # FPGA: total wall-clock and separately timed internal stages
    fpga_predictions_run, stage = run_fpga_pipeline(return_timings=True)
    fpga_ms = stage["measured_end_to_end_ms"]
    fpga_times.append(fpga_ms)
    stage["run"] = i + 1
    stage_rows.append(stage)

    print(
        "Run %02d/%02d | CPU %.4f ms | FPGA E2E %.4f ms | "
        "TCP send %.3f | board IP start-done %.3f | board total %.3f | host post %.3f | ONNX %.3f ms"
        % (
            i + 1, BENCHMARK_RUNS, cpu_ms, fpga_ms,
            stage["tcp_send_ms"], stage["board_ip_start_to_done_ms"],
            stage["board_total_ms"], stage["host_postprocessing_ms"], stage["onnx_total_ms"],
        )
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
    "fpga_live_end_to_end_ms": fpga_times,
})

benchmark_df.to_csv(
    BENCHMARK_FILE,
    index=False,
)

stage_df = pd.DataFrame(stage_rows)
stage_df.to_csv(STAGE_BENCHMARK_FILE, index=False)

def print_stage_summary(column, label=None):
    values = stage_df[column].to_numpy(dtype=float)
    print("%-34s median %8.4f ms | P95 %8.4f ms" % (
        label or column, np.median(values), np.percentile(values, 95)
    ))

print("\n========== BENCHMARK SUMMARY ==========")

print("\nCPU pipeline")
print("Median: %.4f ms" % cpu_median)
print("P95:    %.4f ms" % cpu_p95)

print("\nLive FPGA end-to-end (TCP + FPGA + host inference)")
print("Median: %.4f ms" % fpga_median)
print("P95:    %.4f ms" % fpga_p95)

print("\nEnd-to-end speed ratio: %.3fx" % speedup)

print("\nStage breakdown (30 measured live FPGA runs)")
for col, label in [
    ("tcp_send_ms", "TCP send"),
    ("fpga_response_wait_ms", "Response wait (PYNQ + FPGA + return)"),
    ("board_input_dma_wait_ms", "Board input DMA wait (overlaps IP)"),
    ("board_ip_start_to_done_ms", "Board IP start-to-done (overlaps input DMA)"),
    ("board_output_dma_wait_ms", "Board output DMA wait"),
    ("board_total_ms", "Board total processing"),
    ("board_output_copy_ms", "Board output copy"),
    ("output_decode_ms", "Output decode"),
    ("fpga_request_response_ms", "FPGA request/response total"),
    ("edge_correction_ms", "CPU edge correction"),
    ("spectral_scaling_ms", "Spectral scaling"),
    ("pls_auxiliary_ms", "PLS + auxiliary features"),
    ("host_postprocessing_ms", "Host postprocessing subtotal"),
    ("onnx_total_ms", "ONNX N/P/K inference"),
    ("host_after_fpga_ms", "Host work after FPGA response"),
    ("measured_end_to_end_ms", "Measured FPGA end-to-end"),
]:
    print_stage_summary(col, label)

print("\nPer-model ONNX medians")
for col, label in [("onnx_n_ms", "N"), ("onnx_p_ms", "P"), ("onnx_k_ms", "K")]:
    print("%s: %.4f ms" % (label, np.median(stage_df[col].to_numpy(dtype=float))))

print("\nSaved benchmark:")
print(BENCHMARK_FILE)
print("Saved stage breakdown:")
print(STAGE_BENCHMARK_FILE)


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
    "FPGA end-to-end timing includes live TCP transfer, PYNQ DMA, "
    "FPGA preprocessing, edge correction, scalers, PLS, and ONNX. "
    "Board IP start-to-done is a hardware-control interval and overlaps input DMA; "
    "it is not a pure PL-only compute interval. Board total includes measured board-side stages."
)
print(
    "One-time overlay loading is excluded; the TCP connection "
    "remains open throughout warm-up and measured runs."
)
fpga_socket.close()

