import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Soil NPK | Three-Platform Validation", layout="wide")
st.title("Soil NPK Prediction — Three-Platform Validation")
st.caption("Ubuntu CPU · Raspberry Pi CPU · PYNQ-Z2 FPGA-assisted inference")

DEFAULTS = {
    "Ubuntu CPU predictions": "ubuntu_cpu_predictions.csv",
    "Raspberry Pi CPU predictions": "pi_cpu_predictions.csv",
    "FPGA-assisted predictions": "fpga_30_predictions.csv",
    "Reference NPK values": "npk_validation_30_reference.csv",
}
COLS = ["N_pred", "P_pred", "K_pred"]
LABELS = {"N_pred": "Nitrogen (N)", "P_pred": "Phosphorus (P)", "K_pred": "Potassium (K)"}
PLATFORMS = ["Ubuntu CPU", "Raspberry Pi CPU", "FPGA-assisted"]

def load_csv(upload, default_path):
    if upload is not None:
        return pd.read_csv(upload)
    p = Path(default_path)
    if p.exists():
        return pd.read_csv(p)
    return None

def prediction_frame(df, name):
    if df is None:
        return None
    required = {"row_index", *COLS}
    if not required.issubset(df.columns):
        st.error(f"{name} must contain columns: {', '.join(sorted(required))}")
        return None
    out = df.copy()
    out["row_index"] = pd.to_numeric(out["row_index"], errors="coerce").astype("Int64")
    for c in COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def metrics(y, p):
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R²": np.nan, "n": 0}
    mae = float(np.mean(np.abs(y-p)))
    rmse = float(np.sqrt(np.mean((y-p)**2)))
    denom = float(np.sum((y-np.mean(y))**2))
    r2 = float(1-np.sum((y-p)**2)/denom) if denom > 0 else np.nan
    return {"MAE": mae, "RMSE": rmse, "R²": r2, "n": len(y)}

st.sidebar.header("Data files")
uploads = {}
for label, filename in DEFAULTS.items():
    uploads[label] = st.sidebar.file_uploader(label, type=["csv"], key=filename)

base = Path(__file__).resolve().parent
loaded = {
    "Ubuntu CPU": prediction_frame(load_csv(uploads["Ubuntu CPU predictions"], base / DEFAULTS["Ubuntu CPU predictions"]), "Ubuntu CPU"),
    "Raspberry Pi CPU": prediction_frame(load_csv(uploads["Raspberry Pi CPU predictions"], base / DEFAULTS["Raspberry Pi CPU predictions"]), "Raspberry Pi CPU"),
    "FPGA-assisted": prediction_frame(load_csv(uploads["FPGA-assisted predictions"], base / DEFAULTS["FPGA-assisted predictions"]), "FPGA-assisted"),
}
ref = load_csv(uploads["Reference NPK values"], base / DEFAULTS["Reference NPK values"])
if ref is not None:
    if not {"N", "P", "K"}.issubset(ref.columns):
        st.error("Reference CSV must contain N, P and K columns.")
        ref = None
    else:
        ref = ref.copy()
        for c in ["N", "P", "K"]:
            ref[c] = pd.to_numeric(ref[c], errors="coerce")
        ref = ref.reset_index(names="row_index")

available = {k:v for k,v in loaded.items() if v is not None}
if not available:
    st.info("Upload the three prediction CSV files and the separate reference CSV in the sidebar, or place them beside this app using the expected filenames.")
    st.stop()

# Align all data strictly by row_index; never infer a join from prediction values.
common = None
for df in available.values():
    ids = set(df["row_index"].dropna().astype(int))
    common = ids if common is None else common & ids
if common is None:
    common = set()
ordered_ids = sorted(common)
if not ordered_ids:
    st.error("No common row_index values found across the uploaded prediction files.")
    st.stop()

frames = {}
for name, df in available.items():
    frames[name] = df[df["row_index"].isin(ordered_ids)].sort_values("row_index").set_index("row_index")
st.success(f"{len(ordered_ids)} aligned validation samples loaded.")

tabs = st.tabs(["Overview", "Predictions", "Platform consistency", "Accuracy", "Benchmark"])

with tabs[0]:
    c1,c2,c3 = st.columns(3)
    for col, name in zip([c1,c2,c3], PLATFORMS):
        if name in frames:
            with col:
                st.metric(name, f"{len(frames[name])} samples", "Loaded")
        else:
            with col:
                st.metric(name, "Not loaded")
    st.subheader("System workflow")
    st.markdown("**Same validation spectra → platform preprocessing → common feature pipeline → ONNX N/P/K inference → comparison against reference values.**")
    st.info("The FPGA performs spectral preprocessing. Host-side feature preparation and ONNX inference produce the final N/P/K predictions.")
    st.dataframe(pd.DataFrame([
        ["Ubuntu CPU", "CPU preprocessing + ONNX inference", "Available"],
        ["Raspberry Pi CPU", "CPU preprocessing + ONNX inference", "Available" if "Raspberry Pi CPU" in frames else "Not loaded"],
        ["PYNQ-Z2 FPGA-assisted", "FPGA spectral preprocessing; host-side features + ONNX", "Available" if "FPGA-assisted" in frames else "Not loaded"],
    ], columns=["Platform", "Processing role", "Data status"]), use_container_width=True, hide_index=True)

with tabs[1]:
    selected = st.selectbox("Select validation sample", ordered_ids, format_func=lambda x: f"Sample {x+1} (row_index={x})")
    rows = []
    for platform, df in frames.items():
        r = df.loc[selected]
        rows.append({"Platform": platform, "N": r["N_pred"], "P": r["P_pred"], "K": r["K_pred"]})
    st.dataframe(pd.DataFrame(rows).set_index("Platform").style.format("{:.6f}"), use_container_width=True)
    if ref is not None and selected < len(ref):
        rr = ref[ref["row_index"] == selected]
        if len(rr):
            st.caption(f"Reference PointID: {rr.iloc[0].get('PointID', 'not provided')}")
            st.write({k: float(rr.iloc[0][k]) for k in ["N","P","K"]})

    target = st.selectbox("Prediction chart target", COLS, format_func=lambda x: LABELS[x])
    chart = pd.DataFrame({name: df[target] for name,df in frames.items()})
    if ref is not None:
        ref_idx = ref.set_index("row_index")
        chart["Reference"] = ref_idx.reindex(chart.index)[target[0]]
    st.line_chart(chart, height=320)

with tabs[2]:
    st.subheader("Platform-to-platform numerical differences")
    st.caption("Absolute difference and relative percentage difference are calculated against the selected baseline. Relative difference is undefined where the baseline prediction is zero.")
    baseline = st.selectbox("Baseline platform", list(frames.keys()), index=0)
    for other in frames:
        if other == baseline:
            continue
        st.markdown(f"**{baseline} vs {other}**")
        result = []
        for c in COLS:
            a = frames[baseline][c].to_numpy(float)
            b = frames[other][c].to_numpy(float)
            d = np.abs(a-b)
            rel = np.divide(d, np.abs(a), out=np.full_like(d, np.nan), where=np.abs(a)>1e-12)*100
            result.append({
                "Target": LABELS[c],
                "Mean absolute difference": np.mean(d),
                "Maximum absolute difference": np.max(d),
                "Mean relative difference (%)": np.nanmean(rel),
                "Maximum relative difference (%)": np.nanmax(rel),
            })
        st.dataframe(pd.DataFrame(result).set_index("Target").style.format("{:.8f}"), use_container_width=True)
    st.markdown("**Per-sample differences**")
    target = st.selectbox("Target for per-sample comparison", COLS, key="diff_target", format_func=lambda x: LABELS[x])
    other = st.selectbox("Compare against baseline", [x for x in frames if x != baseline])
    detail = pd.DataFrame({
        "Baseline": frames[baseline][target],
        "Other platform": frames[other][target],
    })
    detail["Absolute difference"] = (detail["Baseline"]-detail["Other platform"]).abs()
    detail["Relative difference (%)"] = np.where(detail["Baseline"].abs()>1e-12, detail["Absolute difference"]/detail["Baseline"].abs()*100, np.nan)
    st.dataframe(detail.style.format("{:.8f}"), use_container_width=True)

with tabs[3]:
    st.subheader("Prediction accuracy against reference laboratory values")
    if ref is None:
        st.warning("Upload the reference CSV to calculate MAE, RMSE and R².")
    else:
        ref_idx = ref.set_index("row_index")
        accuracy_rows = []
        for platform, df in frames.items():
            aligned_ref = ref_idx.reindex(df.index)
            for c in COLS:
                m = metrics(aligned_ref[c[0]].to_numpy(float), df[c].to_numpy(float))
                accuracy_rows.append({"Platform": platform, "Target": LABELS[c], **m})
        st.dataframe(pd.DataFrame(accuracy_rows).set_index(["Platform","Target"]).style.format({"MAE":"{:.4f}","RMSE":"{:.4f}","R²":"{:.4f}"}), use_container_width=True)
        st.caption("Metrics are computed only for aligned rows with valid reference and prediction values. R² on a 30-sample subset should be interpreted cautiously.")

with tabs[4]:
    st.subheader("Recorded benchmark information")
    bench = pd.DataFrame([
        ["Ubuntu CPU", "2.132 ms/sample", "63.962 ms / 30-sample batch", "Not provided"],
        ["Raspberry Pi CPU", "122.269 ms/sample", "3668.077 ms / 30-sample batch", "Not provided"],
        ["FPGA-assisted", "18.361 ms/sample (median)", "653.770 ms total wall time", "5.335 ms median board processing"],
    ], columns=["Platform", "Inference / end-to-end latency", "Batch / total time", "Additional timing"])
    st.dataframe(bench, use_container_width=True, hide_index=True)
    st.warning("These are measurements from separate recorded runs, not a controlled simultaneous benchmark. No end-to-end speedup claim is made. RAM and CPU utilization were not included in the supplied timing records.")
    st.caption("For hardware resource details, use the recorded PYNQ/Vivado resource report; do not infer resource utilization from inference timing.")

st.divider()
st.caption("Validation dashboard · Uses uploaded CSV results; does not modify models, deployment bundles, inference scripts or FPGA bitstreams.")
