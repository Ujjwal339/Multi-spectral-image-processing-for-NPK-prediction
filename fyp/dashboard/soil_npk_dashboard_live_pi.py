#!/usr/bin/env python3


import json
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ============================================================
# Constants
# ============================================================

N_BANDS = 4200
SG_WINDOW = 21
SG_POLY = 2
SG_HALF = SG_WINDOW // 2
TARGETS = ("N", "P", "K")
PRED_COLS = ("N_pred", "P_pred", "K_pred")
CSV_COLUMN_ORDER = ["K_pred", "N_pred", "P_pred", "row_index"]
CHEM_BASE = ("pH", "Clay", "Silt", "Sand", "OC")

NUTRIENT = {
    "N": {"name": "Nitrogen", "unit": "g/kg", "color": "#3F7D4E"},
    "P": {"name": "Phosphorus", "unit": "mg/kg", "color": "#B07A1E"},
    "K": {"name": "Potassium", "unit": "mg/kg", "color": "#5A5FA8"},
}

PLATFORMS = ("Ubuntu CPU", "Raspberry Pi CPU", "FPGA-assisted")
PLATFORM_COLOR = {
    "Ubuntu CPU": "#5B6770",
    "Raspberry Pi CPU": "#B23A5B",
    "FPGA-assisted": "#2E8C83",
    "Reference": "#2A211B",
}
PLATFORM_FILES = {
    "Ubuntu CPU": "ubuntu_cpu_predictions.csv",
    "Raspberry Pi CPU": "pi_cpu_predictions.csv",
    "FPGA-assisted": "fpga_30_predictions.csv",
}
REFERENCE_FILE = "npk_validation_30_reference.csv"
INPUTS_FILE = "npk_validation_30_inputs.csv"
STAGE_FILE = "npk_stage_latency_benchmark.csv"
LATENCY_FILE = "npk_latency_benchmark.csv"

LIVE_ENGINES = {
    "Raspberry Pi": "Raspberry Pi CPU",
    "FPGA-assisted": "FPGA-assisted",
    "Ubuntu CPU (this computer)": "Ubuntu CPU",
}

RECORDED_BENCHMARK = pd.DataFrame([
    {"Platform": "Ubuntu CPU", "Per-sample (ms)": 2.132,
     "Basis": "30-sample batch, median 63.962 ms", "Extra": "-"},
    {"Platform": "Raspberry Pi CPU", "Per-sample (ms)": 122.269,
     "Basis": "30-sample batch, median 3668.077 ms", "Extra": "-"},
    {"Platform": "FPGA-assisted", "Per-sample (ms)": 18.361,
     "Basis": "Median end-to-end per sample (mean 21.366 ms)",
     "Extra": "Median board processing 5.335 ms"},
])

HOME = Path.home()
DEFAULT_DATA_DIR = HOME / "Soil_NPK" / "validation_30"
DEFAULT_EXPORT_DIR = HOME / "Soil_NPK" / "fyp_env" / "onnx_export"
APP_DIR = Path(__file__).resolve().parent

FONT_STACK = "Archivo, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# ============================================================
# Page and style
# ============================================================

st.set_page_config(page_title="Soil NPK prediction", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
    font-family: Archivo, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1440px;}
h1, h2, h3 {font-stretch: 88%; letter-spacing: -0.01em;}
h3 {font-size: 1.28rem; margin-top: .4rem;}

/* Hero: the one bold element. The line is the real mean spectrum. */
.hero {
    background: #2A211B; color: #F1ECE6;
    border-radius: 6px; padding: 1.7rem 1.8rem 1.1rem 1.8rem; margin-bottom: 1.2rem;
}
.hero h1 {
    color: #F1ECE6 !important; font-size: 2.15rem !important; font-weight: 750; font-stretch: 80%;
    margin: 0 0 .35rem 0 !important; padding: 0 !important; line-height: 1.1;
}
.hero h1 a {display: none !important;}
.hero p {color: #CDBFB2; margin: 0 !important; font-size: 1rem; max-width: 62ch;}
.hero svg {display: block; width: 100%; height: 118px; margin-top: .9rem;}
.hero .axis {display: flex; justify-content: space-between; font-size: .8rem; color: #A8998B;}

/* Chemistry strip */
.chem {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: .3rem;}
.chem > div {border-left: 3px solid #6B4F3A; padding: 2px 0 2px 10px;}
.chem .k {font-size: .82rem; opacity: .7;}
.chem .v {font-size: 1.15rem; font-weight: 650; font-variant-numeric: tabular-nums;}

/* Tabs */
div[data-testid="stTabs"] button p {font-size: 1.02rem; font-weight: 650;}

/* Pipeline map */
.pmap {display: grid; grid-template-columns: 170px repeat(3, 1fr); gap: 6px; font-size: .92rem;}
.pmap .h {font-weight: 650; padding: 4px 2px; opacity: .75;}
.pmap .p {font-weight: 650; padding: 10px 4px; display: flex; align-items: center; gap: 8px;}
.pmap .c {padding: 10px 12px; border-radius: 4px; border: 1px solid rgba(128,128,128,.25);}
.pmap .fpga {background: rgba(46,140,131,.16); border-color: rgba(46,140,131,.6); font-weight: 600;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%;}

/* Nutrient result cards */
.ncard {border: 1px solid rgba(128,128,128,.28); border-top: 4px solid var(--nc);
        border-radius: 4px; padding: .8rem 1rem .7rem 1rem; height: 100%;}
.ncard .t {font-weight: 700; font-size: 1.02rem;}
.ncard .u {opacity: .65; font-size: .85rem; margin-left: 4px; font-weight: 500;}
.ncard table {width: 100%; border-collapse: collapse; margin-top: .45rem;}
.ncard td {padding: 3px 0; font-size: .95rem; font-variant-numeric: tabular-nums;}
.ncard td.v {text-align: right; font-weight: 650;}
.ncard tr.ref td {border-top: 1px solid rgba(128,128,128,.3); padding-top: 6px; opacity: .8;}

/* Status line in sidebar */
.status {font-size: .88rem; margin: 2px 0; display: flex; gap: 8px; align-items: baseline;}
.ok {color: #2E8C83;} .bad {color: #B23A5B;} .unk {opacity: .55;}

.note {opacity: .72; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# Helpers
# ============================================================


def norm(value):
    return str(value).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def find_col(columns, wanted):
    lookup = {norm(c): c for c in columns}
    key = norm(wanted)
    if key not in lookup:
        raise KeyError("Column '%s' not found." % wanted)
    return lookup[key]


@st.cache_data(show_spinner=False)
def read_csv_bytes(data):
    return pd.read_csv(BytesIO(data))


def load_table(upload, folder, filename):
    """Return (DataFrame or None, source description)."""
    if upload is not None:
        return read_csv_bytes(upload.getvalue()), "uploaded"
    for base in (folder, APP_DIR):
        path = Path(base) / filename
        if path.is_file():
            return read_csv_bytes(path.read_bytes()), str(path)
    return None, "not found"


def validate_predictions(df, name, problems):
    if df is None:
        return None
    missing = {"row_index", *PRED_COLS}.difference(df.columns)
    if missing and looks_like_spectra(df):
        problems.append("%s: this file contains spectra, not predictions. Remove it from the %s "
                        "predictions slot and open the Predict a file tab to run the models on it."
                        % (name, name))
        return None
    if missing:
        problems.append("%s: missing column(s) %s. Expected exactly K_pred, N_pred, P_pred, row_index."
                        % (name, ", ".join(sorted(missing))))
        return None
    out = df.copy()
    for c in ("row_index", *PRED_COLS):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if out["row_index"].isna().any() or out["row_index"].duplicated().any():
        problems.append("%s: row_index must be unique numbers." % name)
        return None
    if out[list(PRED_COLS)].isna().any().any():
        problems.append("%s: prediction columns contain blank or non-numeric values." % name)
        return None
    out["row_index"] = out["row_index"].astype(int)
    return out.set_index("row_index").sort_index()


def validate_reference(df, problems):
    if df is None:
        return None
    if not set(TARGETS).issubset(df.columns):
        problems.append("Reference: N, P and K columns are required.")
        return None
    out = df.copy()
    for c in TARGETS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "row_index" not in out.columns:
        out.insert(0, "row_index", np.arange(len(out)))
    out["row_index"] = pd.to_numeric(out["row_index"], errors="coerce")
    if out["row_index"].isna().any() or out["row_index"].duplicated().any():
        problems.append("Reference: row_index must be unique numbers.")
        return None
    out["row_index"] = out["row_index"].astype(int)
    return out.set_index("row_index").sort_index()


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R²": np.nan, "Bias": np.nan, "n": 0}
    err = p - y
    ss = float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R²": float(1 - np.sum(err ** 2) / ss) if ss > 0 else np.nan,
        "Bias": float(np.mean(err)),
        "n": int(len(y)),
    }


def wavelength_of(col, i):
    try:
        return float("".join(ch for ch in str(col) if ch.isdigit() or ch == "."))
    except ValueError:
        return 400.0 + 0.5 * i


def style_fig(fig, height=360, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=40, b=8),
        font=dict(family=FONT_STACK, size=13),
        hoverlabel=dict(font_family=FONT_STACK),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, title=None),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,.15)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,.15)", zeroline=False)
    return fig


def r2_shade(value):
    """Green tint that deepens with R² (0 to 1). Plain CSS, so no matplotlib needed."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v):
        return ""
    v = max(0.0, min(1.0, v))
    return "background-color: rgba(63, 111, 82, %.2f)" % (0.06 + 0.5 * v)


PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "autoScale2d"]}


def show_fig(fig, key=None, **kw):
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key, **kw)


def to_platform_csv(frame):
    """Exact deliverable format: K_pred, N_pred, P_pred, row_index."""
    out = frame.reset_index()[CSV_COLUMN_ORDER].copy()
    return out.to_csv(index=False).encode("utf-8")


# ============================================================
# Live inference: local engine (mirrors pi_npk_server.py and
# fpga_npk_live_integration.py)
# ============================================================


class LocalEngine:
    def __init__(self, bundle_path, model_dir):
        import joblib
        import onnxruntime as ort

        self.bundle = joblib.load(str(bundle_path))
        self.prep = self.bundle["preprocessing"]
        self.band_cols = list(self.bundle["band_cols"])
        if len(self.band_cols) != N_BANDS:
            raise ValueError("Bundle must contain exactly 4200 band columns.")
        cfg = self.bundle["spectral_preprocessing"]
        self.window = int(cfg.get("savgol_window", SG_WINDOW))
        self.poly = int(cfg.get("savgol_polyorder", SG_POLY))
        self.sessions = {}
        for t in TARGETS:
            path = Path(model_dir) / ("npk_%s_fold1.onnx" % t.lower())
            if not path.is_file():
                raise FileNotFoundError("ONNX model not found: %s" % path)
            self.sessions[t] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    # -- chemistry: same formulas as training / Pi server
    def chemistry(self, rows):
        base = pd.DataFrame(rows)
        base = base.loc[:, list(CHEM_BASE)].apply(pd.to_numeric, errors="coerce")
        ph, clay, silt, sand, oc = [base[c].to_numpy(np.float64) for c in CHEM_BASE]
        f = {
            "pH": ph, "Clay": clay, "Silt": silt, "Sand": sand, "OC": oc,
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
        cols = list(self.prep["chem_columns"])
        frame = pd.DataFrame({c: f[c] for c in cols}, columns=cols)
        x = self.prep["chem_imputer"].transform(frame)
        return self.prep["chem_scaler"].transform(x).astype(np.float32)

    # -- CPU spectral preprocessing: SNV -> SG smoothing / first derivative
    def cpu_channels(self, raw):
        from scipy.signal import savgol_filter

        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        medians = np.asarray(self.prep["band_medians"], dtype=np.float64).reshape(1, -1)
        raw = np.where(np.isfinite(raw), raw, medians)
        mean = raw.mean(axis=1, keepdims=True)
        std = np.sqrt(((raw - mean) ** 2).mean(axis=1, keepdims=True))
        snv = (raw - mean) / (std + 1e-8)
        smooth = savgol_filter(snv, self.window, self.poly, deriv=0, delta=1.0, axis=1, mode="interp")
        deriv = savgol_filter(snv, self.window, self.poly, deriv=1, delta=1.0, axis=1, mode="interp")
        return smooth, deriv

    # -- scalers, PLS and auxiliary vectors
    def model_inputs(self, smooth, deriv, chem):
        s = self.prep["spectral_scalers"][0].transform(np.asarray(smooth, np.float32).reshape(-1, N_BANDS))
        d = self.prep["spectral_scalers"][1].transform(np.asarray(deriv, np.float32).reshape(-1, N_BANDS))
        spectra = np.stack((s, d), axis=1).astype(np.float32)
        flat = np.concatenate((spectra[:, 0, :], spectra[:, 1, :]), axis=1).astype(np.float32)
        aux = {}
        for t in TARGETS:
            scores = self.prep["pls_models"][t].transform(flat)
            scores = self.prep["pls_scalers"][t].transform(scores).astype(np.float32)
            aux[t] = scores if t == "N" else np.concatenate((chem, scores), axis=1).astype(np.float32)
        return spectra, aux

    # -- ONNX and inverse target transform from bundle metadata
    def infer(self, spectra, aux, timings=None):
        out = {}
        for t in TARGETS:
            t0 = time.perf_counter()
            pred = self.sessions[t].run(None, {"spectra": spectra, "auxiliary": aux[t]})[0]
            x = np.asarray(pred, dtype=np.float64).reshape(-1)
            info = self.bundle["targets"][t]
            if t == "K" and info.get("k_inverse_transform_clip_standardized") is not None:
                lo, hi = info["k_inverse_transform_clip_standardized"]
                x = np.clip(x, float(lo), float(hi))
            x = x * float(info["target_std"]) + float(info["target_mean"])
            if info["target_transform"] == "log1p":
                x = np.expm1(x)
            elif info["target_transform"] != "raw":
                raise ValueError("Unsupported target transform: %s" % info["target_transform"])
            if t in ("N", "K"):
                x = np.maximum(x, 0.0)
            out[t] = x
            if timings is not None:
                timings["onnx_%s_ms" % t.lower()] = (time.perf_counter() - t0) * 1000.0
        return out

    def predict_cpu(self, raw, chem_rows):
        timings = {}
        t0 = time.perf_counter()
        chem = self.chemistry(chem_rows)
        smooth, deriv = self.cpu_channels(raw)
        timings["preprocessing_ms"] = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        spectra, aux = self.model_inputs(smooth, deriv, chem)
        timings["features_ms"] = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        pred = self.infer(spectra, aux, timings)
        timings["onnx_total_ms"] = (time.perf_counter() - t2) * 1000.0
        timings["compute_ms"] = (time.perf_counter() - t0) * 1000.0
        return pred, timings

    def predict_fpga(self, raw, chem_row, client):
        raw32 = np.asarray(raw, dtype=np.float32).reshape(-1)
        if raw32.size != N_BANDS or not np.all(np.isfinite(raw32)):
            raise ValueError("FPGA input must be 4200 finite bands.")
        # CPU edge reference prepared before timing starts, as in
        # fpga_npk_live_integration.py (cpu_smooth / cpu_derivative).
        cpu_s, cpu_d = self.cpu_channels(raw32.astype(np.float64))
        chem = self.chemistry([chem_row])

        timings = {}
        t0 = time.perf_counter()
        smooth, deriv, board = client.process(raw32)
        timings.update(board)
        t1 = time.perf_counter()
        smooth[:SG_HALF] = cpu_s[0, :SG_HALF]
        smooth[-SG_HALF:] = cpu_s[0, -SG_HALF:]
        deriv[:SG_HALF] = cpu_d[0, :SG_HALF]
        deriv[-SG_HALF:] = cpu_d[0, -SG_HALF:]
        timings["edge_correction_ms"] = (time.perf_counter() - t1) * 1000.0
        if not (np.all(np.isfinite(smooth)) and np.all(np.isfinite(deriv))):
            raise RuntimeError("FPGA returned non-finite values.")
        t2 = time.perf_counter()
        spectra, aux = self.model_inputs(smooth, deriv, chem)
        timings["features_ms"] = (time.perf_counter() - t2) * 1000.0
        t3 = time.perf_counter()
        pred = self.infer(spectra, aux, timings)
        timings["onnx_total_ms"] = (time.perf_counter() - t3) * 1000.0
        timings["compute_ms"] = (time.perf_counter() - t0) * 1000.0
        return pred, timings


@st.cache_resource(show_spinner="Loading deployment bundle and ONNX models...")
def get_engine(bundle_path, model_dir):
    return LocalEngine(bundle_path, model_dir)


@st.cache_resource(show_spinner=False)
def get_bundle_band_cols(bundle_path):
    import joblib
    return list(joblib.load(str(bundle_path))["band_cols"])


# ============================================================
# Live inference: device clients
# ============================================================


class FpgaClient:
    """Persistent TCP client for /home/xilinx/fpga_tcp_server.py (NPK2)."""

    HEADER_BYTES = 24
    MAGIC = b"NPK2"

    def __init__(self, host, port, timeout=30.0):
        self.host, self.port, self.timeout = host, int(port), timeout
        self.sock = None
        self.lock = threading.Lock()

    def connect(self):
        if self.sock is None:
            self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            self.sock.settimeout(self.timeout)
        return True

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _recv_exact(self, size):
        chunks, got = [], 0
        while got < size:
            chunk = self.sock.recv(size - got)
            if not chunk:
                raise ConnectionError("PYNQ server closed the connection.")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def _process_once(self, spectrum):
        self.connect()
        payload = np.ascontiguousarray(spectrum, dtype=np.float32).tobytes()
        t0 = time.perf_counter()
        self.sock.sendall(payload)
        t1 = time.perf_counter()
        header = self._recv_exact(self.HEADER_BYTES)
        magic, in_dma, ip_done, out_dma, board_total, copy_us = struct.unpack("!4sIIIII", header)
        if magic != self.MAGIC:
            raise RuntimeError("Unexpected protocol from PYNQ server; expected NPK2.")
        body = self._recv_exact(2 * N_BANDS * 4)
        t2 = time.perf_counter()
        out = np.frombuffer(body, dtype=np.float32).copy()
        t3 = time.perf_counter()
        timings = {
            "tcp_send_ms": (t1 - t0) * 1000.0,
            "fpga_response_wait_ms": (t2 - t1) * 1000.0,
            "output_decode_ms": (t3 - t2) * 1000.0,
            "fpga_request_response_ms": (t3 - t0) * 1000.0,
            "board_input_dma_wait_ms": in_dma / 1000.0,
            "board_ip_start_to_done_ms": ip_done / 1000.0,
            "board_output_dma_wait_ms": out_dma / 1000.0,
            "board_total_ms": board_total / 1000.0,
            "board_output_copy_ms": copy_us / 1000.0,
        }
        return out[:N_BANDS], out[N_BANDS:], timings

    def process(self, spectrum):
        with self.lock:
            try:
                return self._process_once(spectrum)
            except socket.timeout:
                # No reply: usually another client holds the single-client
                # PYNQ server. Retrying would only wait again.
                self.close()
                raise TimeoutError(
                    "No response from the PYNQ-Z2 within %.0f s. The FPGA server handles one client "
                    "at a time; close any other script using it (for example "
                    "fpga_npk_live_integration.py) and try again." % self.timeout)
            except (ConnectionError, BrokenPipeError, ConnectionResetError, OSError):
                # One clean retry on a fresh connection; a half-finished
                # exchange would leave the stream out of sync.
                self.close()
                try:
                    return self._process_once(spectrum)
                except Exception:
                    self.close()
                    raise

    def check(self):
        with self.lock:
            self.connect()
            return "Connected to %s:%d" % (self.host, self.port)

    def disconnect(self):
        with self.lock:
            self.close()


@st.cache_resource(show_spinner=False)
def get_fpga_client(host, port):
    return FpgaClient(host, port)


def http_json(url, payload=None, timeout=15):
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("HTTP %d from Pi: %s" % (exc.code, detail))


def pi_predict(base_url, raw, chem_row):
    t0 = time.perf_counter()
    result = http_json(base_url.rstrip("/") + "/predict",
                       {"spectra": [float(v) for v in raw], "chemistry": chem_row}, timeout=90)
    wall = (time.perf_counter() - t0) * 1000.0
    if result.get("status") != "ok" or not result.get("predictions"):
        raise RuntimeError("Unexpected Pi response: %s" % result)
    p = result["predictions"][0]
    return ({t: float(p[t]) for t in TARGETS},
            {"compute_ms": float(result["timing_ms"]["inference_total"]), "roundtrip_ms": wall})


# ============================================================
# Predict a spectra file (new soil samples, LUCAS spectra format)
# ============================================================

CHEM_ALIASES = {
    "pH": ["pH", "pH_H2O", "pH(H2O)", "pH_in_H2O"],
    "Clay": ["Clay"], "Silt": ["Silt"], "Sand": ["Sand"],
    "OC": ["OC", "Organic_Carbon", "SOC"],
}
REF_ALIASES = {"N": ["N", "N_total", "nitrogen"], "P": ["P", "P_total", "phosphorus"],
               "K": ["K", "K_total", "potassium"]}
ID_ALIASES = ["PointID", "pointid", "POINTID", "Point_ID"]
CHEMISTRY_FILE = "lucas_npk_clean.csv"


def resolve_any(columns, names):
    lookup = {norm(c): c for c in columns}
    for n in names:
        if norm(n) in lookup:
            return lookup[norm(n)]
    return None


def match_bands(columns, wanted):
    """Match bundle band names to file columns by wavelength value (400 == 400.0)."""
    by_value = {}
    for c in columns:
        try:
            by_value.setdefault(round(float(str(c).strip()), 3), c)
        except ValueError:
            pass
    found, missing = [], []
    for w in wanted:
        try:
            key = round(float(str(w).strip()), 3)
        except ValueError:
            key = None
        if key in by_value:
            found.append(by_value[key])
        else:
            missing.append(w)
    return found, missing


def looks_like_spectra(df):
    numeric = 0
    for c in df.columns:
        try:
            float(str(c))
            numeric += 1
        except ValueError:
            pass
    return numeric >= 1000


def describe_wrong_layout(spec_bytes):
    """Explain files that are not one-spectrum-per-row LUCAS tables (e.g. instrument exports)."""
    text = spec_bytes[:200000].decode("utf-8", errors="replace").splitlines()
    for skip in range(min(20, len(text))):
        try:
            df = pd.read_csv(BytesIO(spec_bytes), skiprows=skip, low_memory=False)
        except Exception:
            continue
        if df.shape[1] < 2:
            continue
        first = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        if first.notna().mean() > 0.9 and len(first) > 20 and first.between(200, 3000).all():
            return ("This file stores one spectrum per column, with wavelengths %.1f to %.1f nm down the "
                    "first column (%d bands, %d spectra). The model needs one spectrum per row with all "
                    "4,200 LUCAS wavelengths from 400 to 2499.5 nm, so this file cannot be predicted."
                    % (first.min(), first.max(), first.notna().sum(), df.shape[1] - 1))
    return None


@st.cache_data(show_spinner="Preparing spectra...")
def average_spectra(spec_bytes, wanted_bands):
    """Average repeat scans per PointID, as load_spectra_table() did in training.

    Returns (averaged table, note, has_point_id). Without a PointID column every row
    is treated as its own sample, so nothing is averaged.
    """
    try:
        spec = pd.read_csv(BytesIO(spec_bytes), low_memory=False)
    except Exception:
        spec = None
    bands, missing = (match_bands(spec.columns, wanted_bands) if spec is not None
                      else ([], list(wanted_bands)))
    if missing:
        layout = describe_wrong_layout(spec_bytes)
        if layout:
            raise ValueError(layout)
        if len(missing) == len(wanted_bands):
            raise ValueError("No wavelength columns were found. The model needs one spectrum per row, with "
                             "columns named by wavelength (400, 400.5, ... 2499.5 nm) as in the LUCAS files.")
        raise ValueError("The spectra file is missing %d of the model's 4,200 wavelengths (first: %s). "
                         "The model needs LUCAS spectra from 400 to 2499.5 nm."
                         % (len(missing), missing[0]))
    id_col = resolve_any(spec.columns, ID_ALIASES)
    has_point_id = id_col is not None
    if has_point_id:
        ids = spec[id_col].astype(str)
    else:
        label_col = resolve_any(spec.columns, ["SampleID", "Sample", "Name", "ID", "Label"])
        if label_col is not None and not spec[label_col].astype(str).duplicated().any():
            ids = spec[label_col].astype(str)
        else:
            ids = pd.Series(["row_%d" % (i + 1) for i in range(len(spec))])
    ids = pd.Series(ids.str.strip().values, name="PointID")
    country_col = resolve_any(spec.columns, ["NUTS_0", "NUTS0", "COUNTRY"])
    values = spec[bands].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    values.columns = list(wanted_bands)
    grouped = values.groupby(ids, sort=False)
    avg = grouped.mean()
    avg.index.name = "PointID"
    lead = {"Scans": grouped.size()}
    if country_col is not None:
        lead = {"Country": spec[country_col].reset_index(drop=True).groupby(ids, sort=False).first(), **lead}
    avg = pd.concat([pd.DataFrame(lead), avg], axis=1)
    avg.index.name = "PointID"

    if has_point_id:
        note = ("%d rows in the file became %d soil points after averaging repeat scans of the same PointID."
                % (len(spec), len(avg)))
    else:
        note = ("No PointID column, so each of the %d rows is predicted as its own sample. If the file "
                "has repeat scans of the same soil, add a PointID column so they are averaged as in "
                "training." % len(avg))
    return avg, note, has_point_id


def finish_points(joined, wanted_bands, notes):
    no_chem = joined[list(CHEM_BASE)].isna().any(axis=1)
    bad_spec = ~np.isfinite(joined[list(wanted_bands)].to_numpy(float)).all(axis=1)
    if no_chem.any():
        notes.append("%d point(s) have no complete chemistry (pH, Clay, Silt, Sand, OC) and are skipped."
                     % int(no_chem.sum()))
    if bad_spec.any():
        notes.append("%d point(s) have missing spectral values and are skipped." % int(bad_spec.sum()))
    ready = joined[~no_chem & ~bad_spec].reset_index()
    skipped = joined[no_chem | bad_spec].index.tolist()
    return ready, notes, skipped


@st.cache_data(show_spinner="Joining chemistry...")
def prepare_spectra_file(spec_bytes, chem_bytes, wanted_bands):
    """Averaged spectra joined to a chemistry file on PointID."""
    avg, note, has_point_id = average_spectra(spec_bytes, wanted_bands)
    if not has_point_id:
        raise ValueError("The spectra file has no PointID column, so its rows cannot be matched to the "
                         "chemistry file. Add PointID to the spectra file, or choose 'A location' or "
                         "'My own values' as the chemistry source.")
    chem = pd.read_csv(BytesIO(chem_bytes), low_memory=False)
    cid = resolve_any(chem.columns, ID_ALIASES)
    if cid is None:
        raise ValueError("The chemistry file has no PointID column.")
    cols = {k: resolve_any(chem.columns, v) for k, v in CHEM_ALIASES.items()}
    absent = [k for k, v in cols.items() if v is None]
    if absent:
        raise ValueError("The chemistry file is missing: %s." % ", ".join(absent))
    refs = {k: resolve_any(chem.columns, v) for k, v in REF_ALIASES.items()}
    keep = {cid: "PointID", **{v: k for k, v in cols.items()},
            **{v: "lab_" + k for k, v in refs.items() if v is not None}}
    chem = chem[list(keep)].rename(columns=keep)
    chem["PointID"] = chem["PointID"].astype(str).str.strip()
    for c in chem.columns:
        if c != "PointID":
            chem[c] = pd.to_numeric(chem[c], errors="coerce")
    chem = chem.drop_duplicates("PointID").set_index("PointID")
    return finish_points(avg.join(chem, how="left"), wanted_bands, [note])


def prepare_with_constant_chemistry(spec_bytes, values, wanted_bands):
    """Averaged spectra with one chemistry set applied to every point (one field or site)."""
    avg, note, _ = average_spectra(spec_bytes, wanted_bands)
    joined = avg.copy()
    for c in CHEM_BASE:
        joined[c] = float(values[c])
    return finish_points(joined, wanted_bands, [note])


# ------------------------------------------------------------
# Soil chemistry by location: ISRIC SoilGrids 2.0 over WCS, and
# OpenStreetMap Nominatim for place names. The SoilGrids REST API
# is paused by ISRIC, so the stable Web Coverage Service is used.
# ------------------------------------------------------------

SOILGRIDS_WCS = "https://maps.isric.org/mapserv"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
HTTP_AGENT = "SoilNPKDashboard/1.0 (soil NPK research prototype)"
# LUCAS name -> (SoilGrids property, divide mapped value by this for LUCAS units)
SOILGRIDS_PROPS = {"pH": ("phh2o", 10.0), "Clay": ("clay", 10.0), "Silt": ("silt", 10.0),
                   "Sand": ("sand", 10.0), "OC": ("soc", 10.0)}
# LUCAS topsoil is 0-20 cm: 0-5 cm (5 cm), 5-15 cm (10 cm), and half of 15-30 cm (5 cm).
SOILGRIDS_DEPTHS = (("0-5cm", 5.0), ("5-15cm", 10.0), ("15-30cm", 5.0))
SOILGRIDS_NODATA = -32768


def parse_coordinates(text):
    import re
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*", text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude must be between -90 and 90 and longitude between -180 and 180.")
    return lat, lon


@st.cache_data(show_spinner="Finding the place...", ttl=24 * 3600)
def geocode(place):
    import urllib.parse
    url = NOMINATIM + "?" + urllib.parse.urlencode({"q": place, "format": "json", "limit": 1})
    req = urllib.request.Request(url, headers={"User-Agent": HTTP_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        hits = json.loads(resp.read().decode("utf-8"))
    if not hits:
        raise ValueError("No place called '%s' was found. Try a nearby town, or enter latitude, longitude."
                         % place)
    return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0].get("display_name", place)


def soilgrids_value(prop, depth, lat, lon, half=0.004):
    """Mean prediction at the pixel containing (lat, lon), in SoilGrids mapped units."""
    import urllib.parse
    import tifffile

    cov = "%s_%s_mean" % (prop, depth)
    params = [("map", "/map/%s.map" % prop), ("SERVICE", "WCS"), ("VERSION", "2.0.1"),
              ("REQUEST", "GetCoverage"), ("COVERAGEID", cov), ("FORMAT", "image/tiff"),
              ("SUBSET", "long(%.6f,%.6f)" % (lon - half, lon + half)),
              ("SUBSET", "lat(%.6f,%.6f)" % (lat - half, lat + half)),
              ("SUBSETTINGCRS", "http://www.opengis.net/def/crs/EPSG/0/4326"),
              ("OUTPUTCRS", "http://www.opengis.net/def/crs/EPSG/0/4326")]
    req = urllib.request.Request(SOILGRIDS_WCS + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": HTTP_AGENT})
    with urllib.request.urlopen(req, timeout=40) as resp:
        data = resp.read()
    if not data[:4] in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError("SoilGrids returned no map for %s: %s"
                           % (cov, data[:160].decode("utf-8", errors="replace").strip()))
    arr = np.asarray(tifffile.imread(BytesIO(data)), dtype=float).squeeze()
    if arr.ndim != 2 or arr.size == 0:
        return None
    arr[arr <= SOILGRIDS_NODATA + 1] = np.nan
    centre = arr[arr.shape[0] // 2, arr.shape[1] // 2]
    if np.isfinite(centre):
        return float(centre)
    return float(np.nanmedian(arr)) if np.isfinite(arr).any() else None


@st.cache_data(show_spinner="Looking up SoilGrids...", ttl=7 * 24 * 3600)
def soilgrids_chemistry(lat, lon):
    """pH, Clay, Silt, Sand (%) and OC (g/kg) for 0-20 cm, the LUCAS topsoil depth."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = [(name, prop, depth) for name, (prop, _) in SOILGRIDS_PROPS.items() for depth, _ in SOILGRIDS_DEPTHS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        raw = list(pool.map(lambda j: soilgrids_value(j[1], j[2], lat, lon), jobs))
    by_depth = {}
    for (name, _, depth), value in zip(jobs, raw):
        div = SOILGRIDS_PROPS[name][1]
        by_depth.setdefault(name, {})[depth] = None if value is None else value / div
    result, detail = {}, []
    for name in SOILGRIDS_PROPS:
        num = den = 0.0
        for depth, weight in SOILGRIDS_DEPTHS:
            v = by_depth[name][depth]
            if v is not None:
                num += v * weight
                den += weight
        result[name] = num / den if den > 0 else None
        detail.append({"Property": name, **{d: by_depth[name][d] for d, _ in SOILGRIDS_DEPTHS},
                       "0-20 cm": result[name]})
    if any(result[k] is None for k in CHEM_BASE):
        missing = [k for k in CHEM_BASE if result[k] is None]
        raise ValueError("SoilGrids has no data here for %s. The point may be water, urban or outside "
                         "the soil mask; try coordinates in a nearby field." % ", ".join(missing))
    texture = result["Clay"] + result["Silt"] + result["Sand"]
    if texture > 0:
        for k in ("Clay", "Silt", "Sand"):
            result[k] = result[k] * 100.0 / texture
    return result, pd.DataFrame(detail)


def chemistry_inputs(key, defaults):
    """Five editable chemistry fields. Returns a dict, or None until all are filled."""
    labels = {"pH": "pH (in water)", "Clay": "Clay (%)", "Silt": "Silt (%)", "Sand": "Sand (%)",
              "OC": "Organic carbon (g/kg)"}
    limits = {"pH": (2.0, 11.0), "Clay": (0.0, 100.0), "Silt": (0.0, 100.0), "Sand": (0.0, 100.0),
              "OC": (0.0, 600.0)}
    cols = st.columns(5)
    out = {}
    for col, k in zip(cols, CHEM_BASE):
        d = defaults.get(k) if defaults else None
        out[k] = col.number_input(labels[k], min_value=limits[k][0], max_value=limits[k][1],
                                  value=None if d is None else round(float(d), 2), step=0.1,
                                  format="%.2f", key="%s_%s" % (key, k), placeholder="Required")
    if any(v is None for v in out.values()):
        return None
    texture = out["Clay"] + out["Silt"] + out["Sand"]
    if abs(texture - 100.0) > 3.0:
        st.warning("Clay, silt and sand add up to %.1f%%. In LUCAS they add up to about 100%%." % texture)
    return out


def render_file_tab():
    st.subheader("Predict N, P and K for a spectra file")
    st.markdown(
        '<p class="note">Upload LUCAS-format spectra: one spectrum per row with the 4,200 wavelengths from '
        '400 to 2499.5 nm. If there is a PointID column, repeat scans of the same point are averaged, as '
        'in training, and chemistry files are matched by it. The phosphorus and '
        'potassium models also need pH, Clay, Silt, Sand and organic carbon. Take them from a chemistry '
        'file, look them up for a location, or type them in.</p>', unsafe_allow_html=True)

    spec_up = st.file_uploader("Spectra CSV", type=["csv"], key="pf_spec")
    source = st.segmented_control("Soil chemistry from", ["A chemistry file", "A location", "My own values"],
                                  default="A chemistry file", key="pf_src") or "A chemistry file"
    chem_bytes = chem_values = None
    chem_label = ""

    if source == "A chemistry file":
        chem_up = st.file_uploader("Chemistry CSV with PointID, pH, Clay, Silt, Sand and OC",
                                   type=["csv"], key="pf_chem",
                                   help="For example lucas_npk_clean.csv. Lab N, P and K in the same file "
                                        "are used to check the predictions.")
        if chem_up is not None:
            chem_bytes, chem_label = chem_up.getvalue(), "Chemistry file %s" % chem_up.name
        else:
            for base in (Path(data_dir), Path(data_dir).parent, HOME / "Soil_NPK",
                         HOME / "Soil_NPK" / "fyp_env", DEFAULT_EXPORT_DIR.parent, APP_DIR):
                candidate = base / CHEMISTRY_FILE
                if candidate.is_file():
                    chem_bytes, chem_label = candidate.read_bytes(), "Chemistry file %s" % candidate
                    st.caption("Using chemistry from %s" % candidate)
                    break

    elif source == "A location":
        st.markdown('<p class="note">Enter a place name or coordinates. Values come from ISRIC SoilGrids '
                    '2.0, a global map of modelled soil properties at 250 m resolution, averaged over '
                    '0-20 cm to match the LUCAS topsoil samples. They apply to every point in the file, '
                    'and you can adjust them before predicting.</p>', unsafe_allow_html=True)
        l1, l2 = st.columns([4, 1])
        place = l1.text_input("Place or latitude, longitude", key="pf_place",
                              placeholder="e.g. Leuven, Belgium  or  50.88, 4.70")
        l2.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if l2.button("Look up", width="stretch", key="pf_lookup_btn", disabled=not (place or "").strip()):
            try:
                coords = parse_coordinates(place)
                if coords is None:
                    lat, lon, name = geocode(place.strip())
                else:
                    (lat, lon), name = coords, "%.5f, %.5f" % coords
                values, detail = soilgrids_chemistry(round(lat, 5), round(lon, 5))
                ss["pf_lookup"] = {"lat": lat, "lon": lon, "name": name, "values": values, "detail": detail,
                                   "id": "%.5f_%.5f" % (lat, lon)}
            except ModuleNotFoundError:
                st.error("Reading SoilGrids maps needs the tifffile package: pip install tifffile")
            except urllib.error.URLError as exc:
                st.error("Could not reach the service (%s). Check the internet connection; ISRIC and "
                         "OpenStreetMap must be reachable from this computer." % exc.reason)
            except Exception as exc:
                st.error(str(exc))
        found = ss.get("pf_lookup")
        if found:
            m1, m2 = st.columns([2, 3], gap="large")
            with m1:
                st.map(pd.DataFrame({"lat": [found["lat"]], "lon": [found["lon"]]}), zoom=9, height=230)
                st.caption(found["name"])
            with m2:
                st.dataframe(found["detail"].set_index("Property").style.format("{:.2f}", na_rep="no data"),
                             width="stretch")
                st.caption("Per-depth values from SoilGrids and their 0-20 cm average. Clay, silt and sand "
                           "are rescaled to add up to 100%.")
            st.markdown("**Values used for prediction**")
            chem_values = chemistry_inputs("pf_sg_" + found["id"], found["values"])
            chem_label = "SoilGrids estimate at %.5f, %.5f" % (found["lat"], found["lon"])

    else:
        st.markdown('<p class="note">Use this when you have a soil test for the field. The values apply '
                    'to every point in the file.</p>', unsafe_allow_html=True)
        chem_values = chemistry_inputs("pf_manual", None)
        chem_label = "Entered by user"

    if chem_values is not None:
        chem_label += " (pH %.2f, Clay %.1f%%, Silt %.1f%%, Sand %.1f%%, OC %.1f g/kg)" % tuple(
            chem_values[k] for k in CHEM_BASE)

    if spec_up is None:
        st.info("Upload a spectra CSV to begin.")
        return
    try:
        wanted = tuple(get_bundle_band_cols(bundle_path))
    except Exception as exc:
        st.error("Could not read the deployment bundle at %s (%s). Set its path in the sidebar under "
                 "Model files." % (bundle_path, exc))
        return
    try:
        if source == "A chemistry file":
            if chem_bytes is None:
                st.warning("Add a chemistry CSV with PointID, pH, Clay, Silt, Sand and OC, or choose "
                           "another chemistry source.")
                return
            ready, notes, skipped = prepare_spectra_file(spec_up.getvalue(), chem_bytes, wanted)
        else:
            if chem_values is None:
                st.info("Fill in all five chemistry values to continue." if source == "My own values"
                        else "Look up a location to fill in the chemistry values.")
                return
            ready, notes, skipped = prepare_with_constant_chemistry(spec_up.getvalue(), chem_values, wanted)
    except Exception as exc:
        st.error(str(exc))
        return

    for n in notes:
        st.caption(n)
    if skipped:
        with st.expander("Skipped points (%d)" % len(skipped)):
            st.write(", ".join(map(str, skipped)))
    if ready.empty:
        st.error("No points have both spectra and complete chemistry. Check that the PointID values "
                 "in the two files match.")
        return
    if source == "A location":
        st.info("These chemistry values are modelled estimates, not measurements, so P and K predictions "
                "carry extra uncertainty. The nitrogen model uses the spectrum only.")


    has_lab = all(("lab_" + t) in ready.columns for t in TARGETS)
    if "Country" in ready.columns:
        countries = ", ".join(sorted(ready["Country"].dropna().astype(str).unique()))
        st.warning("These points are from %s. The model was built from LUCAS 2015 data, and fold 1 held "
                   "out a group of countries for testing. Unless %s was in that held-out group, these "
                   "points were part of the training data, so any accuracy shown here will look better "
                   "than it would on new soil. Your fold-1 out-of-fold predictions file shows which "
                   "countries were held out." % (countries, countries), icon="⚠️")

    e1, e2 = st.columns([3, 2])
    engines = e1.pills("Run on", list(LIVE_ENGINES), selection_mode="multi",
                       default=["Ubuntu CPU (this computer)"], key="pf_eng")
    n = len(ready)
    e2.metric("Points ready", n)
    if st.button("Predict %d point%s" % (n, "" if n == 1 else "s"), type="primary",
                 disabled=not engines, key="pf_run"):
        raw = ready[list(wanted)].to_numpy(float)
        chem_rows = [{c: float(ready.at[i, c]) for c in CHEM_BASE} for i in range(n)]
        out, errors, timing = [], [], {}
        bar = st.progress(0.0, text="Starting")
        total, done = n * len(engines), 0
        engine = None
        if any(LIVE_ENGINES[e] != "Raspberry Pi CPU" for e in engines):
            try:
                engine = get_engine(bundle_path, model_dir)
            except Exception as exc:
                errors.append("Local models could not be loaded: %s" % exc)
        for e in engines:
            plat = LIVE_ENGINES[e]
            t0 = time.perf_counter()
            preds = {t: np.full(n, np.nan) for t in TARGETS}
            try:
                if plat == "Ubuntu CPU":
                    if engine is None:
                        raise RuntimeError("local models not loaded")
                    for a in range(0, n, 32):
                        p, _ = engine.predict_cpu(raw[a:a + 32], chem_rows[a:a + 32])
                        for t in TARGETS:
                            preds[t][a:a + 32] = p[t]
                        done += min(32, n - a)
                        bar.progress(done / total, text="Ubuntu CPU: %d of %d" % (min(a + 32, n), n))
                elif plat == "Raspberry Pi CPU":
                    for a in range(0, n, 10):
                        r = http_json(pi_url.rstrip("/") + "/predict",
                                      {"spectra": raw[a:a + 10].tolist(), "chemistry": chem_rows[a:a + 10]},
                                      timeout=180)
                        for k, item in enumerate(r["predictions"]):
                            for t in TARGETS:
                                preds[t][a + k] = float(item[t])
                        done += min(10, n - a)
                        bar.progress(done / total, text="Raspberry Pi: %d of %d" % (min(a + 10, n), n))
                else:
                    if engine is None:
                        raise RuntimeError("local models not loaded")
                    client = get_fpga_client(fpga_host, int(fpga_port))
                    for i in range(n):
                        p, _ = engine.predict_fpga(raw[i], chem_rows[i], client)
                        for t in TARGETS:
                            preds[t][i] = float(p[t][0])
                        done += 1
                        bar.progress(done / total, text="FPGA-assisted: %d of %d" % (i + 1, n))
            except Exception as exc:
                errors.append("%s stopped: %s: %s" % (e, type(exc).__name__, exc))
            timing[plat] = (time.perf_counter() - t0) * 1000.0
            got = np.isfinite(preds["N"])
            if got.any():
                frame = pd.DataFrame({"Engine": plat, "PointID": ready["PointID"].values,
                                      **{t + "_pred": preds[t] for t in TARGETS}})[got]
                out.append(frame)
        bar.empty()
        ss["file_run"] = {"rows": pd.concat(out, ignore_index=True) if out else pd.DataFrame(),
                          "errors": errors, "timing": timing, "name": spec_up.name,
                          "lab": ready.set_index("PointID")[["lab_" + t for t in TARGETS]] if has_lab else None,
                          "chem": ready.set_index("PointID")[list(CHEM_BASE) + ["Scans"]],
                          "chem_source": chem_label}

    run = ss.get("file_run")
    if not run or run.get("name") != spec_up.name or run.get("chem_source") != chem_label:
        return
    for err in run["errors"]:
        st.error(err)
    res = run["rows"]
    if res.empty:
        return
    st.divider()
    st.subheader("Predictions for %s" % run["name"])
    st.caption("Chemistry: %s." % run.get("chem_source", "unknown"))
    st.caption("  ".join("%s took %.0f ms in total (%.2f ms per point)." % (p, ms, ms / max(1, (res.Engine == p).sum()))
                         for p, ms in run["timing"].items() if (res.Engine == p).any()))

    engines_run = list(dict.fromkeys(res["Engine"]))
    show = st.segmented_control("Show", engines_run, default=engines_run[0], key="pf_show") or engines_run[0]
    view = res[res.Engine == show].set_index("PointID")
    lab = run["lab"]

    if lab is not None:
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                            subplot_titles=["%s, %s" % (t, NUTRIENT[t]["unit"]) for t in TARGETS])
        mrows = []
        for j, t in enumerate(TARGETS, start=1):
            y = lab.reindex(view.index)["lab_" + t]
            p = view[t + "_pred"]
            lo, hi = float(np.nanmin([y.min(), p.min()])), float(np.nanmax([y.max(), p.max()]))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color="rgba(128,128,128,.6)", dash="dot")), row=1, col=j)
            fig.add_trace(go.Scatter(x=y, y=p, mode="markers", showlegend=False, text=view.index,
                                     marker=dict(color=NUTRIENT[t]["color"], size=7, opacity=.75),
                                     hovertemplate="PointID %{text}<br>Lab %{x:.3f}<br>Predicted %{y:.3f}"
                                                   "<extra></extra>"), row=1, col=j)
            mrows.append({"Nutrient": "%s (%s)" % (NUTRIENT[t]["name"], NUTRIENT[t]["unit"]), **metrics(y, p)})
        fig.update_xaxes(title="Lab")
        fig.update_yaxes(title="Predicted", col=1)
        show_fig(style_fig(fig, 340, legend=False), key="pf_scatter")
        st.dataframe(pd.DataFrame(mrows).style.format(
            {"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.4f}", "Bias": "{:+.4f}"}),
            hide_index=True, width="stretch")
    else:
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                            subplot_titles=["%s, %s" % (t, NUTRIENT[t]["unit"]) for t in TARGETS])
        for j, t in enumerate(TARGETS, start=1):
            fig.add_trace(go.Histogram(x=view[t + "_pred"], marker_color=NUTRIENT[t]["color"], nbinsx=20,
                                       showlegend=False), row=1, col=j)
        fig.update_yaxes(title="Points", col=1)
        show_fig(style_fig(fig, 300, legend=False), key="pf_hist")
        st.caption("No lab N, P and K in the chemistry file, so this shows how the predictions are spread.")

    table = view[[t + "_pred" for t in TARGETS]].join(run["chem"])
    if lab is not None:
        table = table.join(lab)
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if c != "Scans"}), width="stretch")

    if len(engines_run) > 1:
        wide = res.pivot(index="PointID", columns="Engine", values=[t + "_pred" for t in TARGETS])
        base_e = engines_run[0]
        diffs = []
        for o in engines_run[1:]:
            for t in TARGETS:
                d = (wide[(t + "_pred", o)] - wide[(t + "_pred", base_e)]).abs()
                diffs.append({"Compared": "%s against %s" % (o, base_e), "Nutrient": NUTRIENT[t]["name"],
                              "Mean absolute difference": d.mean(), "Max absolute difference": d.max()})
        st.markdown("**Agreement between engines**")
        st.dataframe(pd.DataFrame(diffs).style.format({"Mean absolute difference": "{:.3e}",
                                                       "Max absolute difference": "{:.3e}"}),
                     hide_index=True, width="stretch")

    stem = Path(run["name"]).stem
    d1, d2 = st.columns(2)
    full = res.merge(run["chem"].reset_index(), on="PointID", how="left")
    full["chemistry_source"] = run.get("chem_source", "")
    if lab is not None:
        full = full.merge(lab.reset_index(), on="PointID", how="left")
    d1.download_button("Predictions with PointID and chemistry", full.to_csv(index=False).encode(),
                       "%s_npk_predictions.csv" % stem, "text/csv", width="stretch", key="pf_dl_full")
    std = view.reset_index()
    std.insert(0, "row_index", np.arange(len(std)))
    d2.download_button("%s, validation format" % show, std[CSV_COLUMN_ORDER].to_csv(index=False).encode(),
                       "%s_%s_predictions.csv" % (stem, norm(show)), "text/csv", width="stretch",
                       key="pf_dl_std")
    st.caption("The validation-format file has only K_pred, N_pred, P_pred and row_index; row_index follows "
               "the row order of the full file, which also lists PointID.")


# ============================================================
# Session state
# ============================================================

ss = st.session_state
ss.setdefault("device_status", {})
ss.setdefault("live", None)
if "pending_row" in ss:
    ss["row_pick"] = ss.pop("pending_row")

# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.header("Data")
    data_dir = st.text_input("Validation folder", value=str(DEFAULT_DATA_DIR),
                             help="Files are read from here (or from the app folder) by their standard names.")
    with st.expander("Upload files instead"):
        up = {}
        for name, fname in PLATFORM_FILES.items():
            up[name] = st.file_uploader(name + " predictions", type=["csv"], key="up_" + fname)
        up["ref"] = st.file_uploader("Reference values", type=["csv"], key="up_ref")
        up["inputs"] = st.file_uploader("Validation inputs (spectra + chemistry)", type=["csv"], key="up_in")
        up["stage"] = st.file_uploader("FPGA stage benchmark", type=["csv"], key="up_stage")

    st.header("Devices")
    pi_url = st.text_input("Raspberry Pi server", value="http://ujjwal.local:8765")
    c1, c2 = st.columns([3, 2])
    fpga_host = c1.text_input("PYNQ-Z2 address", value="192.168.2.99")
    fpga_port = c2.number_input("Port", value=5001, min_value=1, max_value=65535, step=1)
    with st.expander("Model files on this computer"):
        bundle_path = st.text_input("Deployment bundle",
                                    value=str(DEFAULT_EXPORT_DIR / "npk_fold1_deployment_bundle.joblib"))
        model_dir = st.text_input("ONNX model folder", value=str(DEFAULT_EXPORT_DIR))

    if st.button("Check connections", width="stretch"):
        status = {}
        try:
            h = http_json(pi_url.rstrip("/") + "/health", timeout=8)
            status["pi"] = (h.get("status") == "ok",
                            "Online, bundle %s" % h.get("bundle_version", "?"))
        except Exception as exc:
            status["pi"] = (False, "%s" % exc)
        try:
            status["fpga"] = (True, get_fpga_client(fpga_host, int(fpga_port)).check())
        except Exception as exc:
            get_fpga_client(fpga_host, int(fpga_port)).close()
            status["fpga"] = (False, "%s" % exc)
        try:
            eng = get_engine(bundle_path, model_dir)
            status["local"] = (True, "Bundle %s loaded" % eng.bundle.get("version", "?"))
        except Exception as exc:
            status["local"] = (False, "%s: %s" % (type(exc).__name__, exc))
        ss["device_status"] = status

    if ss["device_status"].get("fpga", (False,))[0]:
        if st.button("Disconnect FPGA", width="stretch",
                     help="Frees the PYNQ-Z2 server so another script can connect."):
            get_fpga_client(fpga_host, int(fpga_port)).disconnect()
            ss["device_status"]["fpga"] = (False, "Disconnected")
            st.rerun()

    labels = {"pi": "Raspberry Pi", "fpga": "PYNQ-Z2 FPGA", "local": "Local models"}
    for key, label in labels.items():
        state = ss["device_status"].get(key)
        if state is None:
            st.markdown('<div class="status"><span class="unk">●</span>%s: not checked</div>' % label,
                        unsafe_allow_html=True)
        else:
            cls = "ok" if state[0] else "bad"
            st.markdown('<div class="status"><span class="%s">●</span><span>%s</span></div>' % (cls, label),
                        unsafe_allow_html=True)
            st.caption(state[1])

# ============================================================
# Load validation data
# ============================================================

problems = []
frames = {}
for name, fname in PLATFORM_FILES.items():
    df, _src = load_table(up[name], data_dir, fname)
    v = validate_predictions(df, name, problems)
    if v is not None:
        frames[name] = v

ref_raw, _ = load_table(up["ref"], data_dir, REFERENCE_FILE)
ref = validate_reference(ref_raw, problems)
inputs_raw, _ = load_table(up["inputs"], data_dir, INPUTS_FILE)
stage_df, _ = load_table(up["stage"], data_dir, STAGE_FILE)
latency_df, _ = load_table(None, data_dir, LATENCY_FILE)

inputs = None
if inputs_raw is not None:
    inputs = inputs_raw.copy()
    if "row_index" in inputs.columns:
        inputs["row_index"] = pd.to_numeric(inputs["row_index"], errors="coerce").astype(int)
    else:
        inputs.insert(0, "row_index", np.arange(len(inputs)))
    inputs = inputs.set_index("row_index").sort_index()

# Spectral columns: the deployment bundle is the authority; fall back to
# numerically named columns when the bundle is not reachable.
band_cols = None
if inputs is not None:
    try:
        lookup = {norm(c): c for c in inputs.columns}
        band_cols = [lookup[norm(c)] for c in get_bundle_band_cols(bundle_path)]
    except Exception:
        numeric = []
        for c in inputs.columns:
            try:
                float(str(c))
                numeric.append(c)
            except ValueError:
                pass
        band_cols = numeric if len(numeric) == N_BANDS else None

wavelengths = (np.array([wavelength_of(c, i) for i, c in enumerate(band_cols)])
               if band_cols else 400.0 + 0.5 * np.arange(N_BANDS))
spectra_matrix = (inputs[band_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
                  if band_cols else None)
chem_cols = {}
if inputs is not None:
    for c in CHEM_BASE:
        try:
            chem_cols[c] = find_col(inputs.columns, c)
        except KeyError:
            pass


def sample_input(row):
    """Raw spectrum and base chemistry for one validation row."""
    missing = [c for c in CHEM_BASE if c not in chem_cols]
    if missing:
        raise KeyError("Chemistry column(s) missing from inputs: %s" % ", ".join(missing))
    raw = spectra_matrix[inputs.index.get_loc(row)].copy()
    chem = {c: float(pd.to_numeric(inputs.loc[row, chem_cols[c]], errors="coerce")) for c in CHEM_BASE}
    return raw, chem


# ============================================================
# Hero with the mean validation spectrum
# ============================================================


def hero_svg():
    if inputs is None or not band_cols:
        return ""
    mean = np.nanmean(spectra_matrix, axis=0)
    idx = np.linspace(0, len(mean) - 1, 700).astype(int)
    y = mean[idx]
    lo, hi = np.nanmin(y), np.nanmax(y)
    y = 108 - (y - lo) / (hi - lo + 1e-12) * 96
    x = np.linspace(0, 1000, len(y))
    pts = " ".join("%.1f,%.1f" % (a, b) for a, b in zip(x, y))
    wmin, wmax = float(wavelengths.min()), float(wavelengths.max())

    def pos(nm):
        return max(0.0, min(1.0, (nm - wmin) / (wmax - wmin)))

    # Stops follow real wavelengths: visible colours up to ~700 nm, then the
    # infrared range in muted earth tones.
    stops = [(400, "#7B5BD6"), (470, "#3F78D8"), (530, "#3BA866"), (580, "#E2C23A"),
             (620, "#E28A2E"), (690, "#C8402F"), (900, "#8C4A36"), (wmax, "#8A7564")]
    stop_xml = "".join('<stop offset="%.3f" stop-color="%s"/>' % (pos(nm), col) for nm, col in stops)
    return (
        '<svg viewBox="0 0 1000 116" preserveAspectRatio="none" role="img" '
        'aria-label="Mean reflectance spectrum of the validation samples">'
        '<defs><linearGradient id="spec" x1="0" x2="1" y1="0" y2="0">%s</linearGradient></defs>'
        '<polyline points="%s" fill="none" stroke="url(#spec)" stroke-width="2.4" '
        'vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>'
        '<div class="axis"><span>%.0f nm</span><span>Mean reflectance of %d validation spectra</span>'
        '<span>%.0f nm</span></div>' % (stop_xml, pts, wmin, len(inputs), wmax)
    )


st.markdown(
    '<div class="hero"><h1>Soil NPK prediction</h1>'
    '<p>Validation results and live inference on Ubuntu, Raspberry Pi and the PYNQ-Z2 FPGA, '
    'using LUCAS 2015 soil spectra and chemistry.</p>%s</div>' % hero_svg(),
    unsafe_allow_html=True)

for p in problems:
    st.error(p)

tab_over, tab_explore, tab_acc, tab_agree, tab_perf, tab_live, tab_file = st.tabs(
    ["Overview", "Explore samples", "Accuracy", "Platform agreement", "Performance", "Live inference",
     "Predict a file"])

# Rendered first so it works even when no validation files are loaded.
with tab_file:
    render_file_tab()

if not frames:
    with tab_over:
        st.info("No validation prediction files found. Point the sidebar to your validation folder, "
                "or upload them there. To run the models on new spectra, use Predict a file.")
    st.stop()

# Align strictly on row_index.
ids = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
if not ids:
    with tab_over:
        st.error("The prediction files share no row_index values.")
    st.stop()
frames = {k: v.loc[ids] for k, v in frames.items()}
ref_aligned = ref.reindex(ids) if ref is not None else None
ss.setdefault("row_pick", ids[0])
if ss["row_pick"] not in ids:
    ss["row_pick"] = ids[0]


def point_id(row):
    if ref is not None and "PointID" in ref.columns and row in ref.index:
        return str(ref.loc[row, "PointID"])
    return "-"


def row_label(row):
    pid = point_id(row)
    return "Sample %d" % row + ("  (PointID %s)" % pid if pid != "-" else "")


# ============================================================
# Tabs
# ============================================================


# ------------------------------------------------------------
# Overview
# ------------------------------------------------------------
with tab_over:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Where each step runs")
        cells = []
        for h in ("", "Spectral preprocessing", "Features", "N, P, K models"):
            cells.append('<div class="h">%s</div>' % h)
        layout = {
            "Ubuntu CPU": ("Ubuntu CPU", "Ubuntu CPU", "ONNX Runtime, Ubuntu"),
            "Raspberry Pi CPU": ("Pi CPU", "Pi CPU", "ONNX Runtime, Pi"),
            "FPGA-assisted": ("PYNQ-Z2 fabric, 10 MHz", "Ubuntu CPU", "ONNX Runtime, Ubuntu"),
        }
        for plat, steps in layout.items():
            cells.append('<div class="p"><span class="dot" style="background:%s"></span>%s</div>'
                         % (PLATFORM_COLOR[plat], plat))
            for i, s in enumerate(steps):
                cls = "c fpga" if (plat == "FPGA-assisted" and i == 0) else "c"
                cells.append('<div class="%s">%s</div>' % (cls, s))
        st.markdown('<div class="pmap">%s</div>' % "".join(cells), unsafe_allow_html=True)
        st.markdown(
            '<p class="note" style="margin-top:.7rem">Preprocessing is SNV, then Savitzky–Golay '
            'smoothing and first derivative (window 21, order 2). Features are the spectral scalers, '
            'PLS scores (20 for N, 25 for P and K) and 15 chemistry features. On the FPGA path the '
            '10 edge bands at each end come back as zero and are replaced with CPU values.</p>',
            unsafe_allow_html=True)

    with right:
        st.subheader("Loaded data")
        rows = []
        for plat in PLATFORMS:
            rows.append({"Dataset": plat, "Rows": len(frames[plat]) if plat in frames else 0,
                         "Status": "Loaded" if plat in frames else "Missing"})
        rows.append({"Dataset": "Reference", "Rows": len(ref) if ref is not None else 0,
                     "Status": "Loaded" if ref is not None else "Missing"})
        rows.append({"Dataset": "Spectra and chemistry", "Rows": len(inputs) if inputs is not None else 0,
                     "Status": "Loaded" if band_cols else ("Bands not matched" if inputs is not None else "Missing")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("%d samples are aligned across the loaded platform files." % len(ids))

    st.subheader("Units")
    u = st.columns(3)
    for col, t in zip(u, TARGETS):
        n = NUTRIENT[t]
        col.markdown(
            '<div class="ncard" style="--nc:%s"><span class="t">%s</span><span class="u">%s</span>'
            '<div class="note" style="margin-top:.35rem">%s per kilogram of soil</div></div>'
            % (n["color"], n["name"], n["unit"],
               "Grams" if n["unit"] == "g/kg" else "Milligrams"), unsafe_allow_html=True)
    st.caption("These are soil concentrations, not fertiliser N-P-K grades or application rates.")

# ------------------------------------------------------------
# Explore samples
# ------------------------------------------------------------


def step_row(delta):
    i = ids.index(ss["row_pick"]) + delta
    ss["row_pick"] = ids[max(0, min(len(ids) - 1, i))]


with tab_explore:
    nav = st.columns([1.3, 1.1, 7.6])
    nav[0].button("Previous", on_click=step_row, args=(-1,), width="stretch")
    nav[1].button("Next", on_click=step_row, args=(1,), width="stretch")
    nav[2].selectbox("Sample", ids, key="row_pick", format_func=row_label, label_visibility="collapsed")
    row = ss["row_pick"]

    c_pred, c_spec = st.columns(2, gap="large")
    with c_pred:
        st.subheader("Predictions for this sample")
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09, subplot_titles=[
            "%s, %s" % (t, NUTRIENT[t]["unit"]) for t in TARGETS])
        for j, t in enumerate(TARGETS, start=1):
            for plat, f in frames.items():
                fig.add_trace(go.Bar(
                    x=[plat.replace(" CPU", "")], y=[f.loc[row, t + "_pred"]], name=plat,
                    marker_color=PLATFORM_COLOR[plat], showlegend=(j == 1),
                    hovertemplate="%s<br>%%{y:.4f} %s<extra></extra>" % (plat, NUTRIENT[t]["unit"])),
                    row=1, col=j)
            if ref_aligned is not None and np.isfinite(ref_aligned.loc[row, t]):
                fig.add_hline(y=float(ref_aligned.loc[row, t]), line_dash="dash",
                              line_color=PLATFORM_COLOR["Reference"], row=1, col=j,
                              annotation_text="Lab", annotation_position="top left")
        fig.update_xaxes(showticklabels=False)
        show_fig(style_fig(fig, 360), key="explore_bars")

        table = []
        for t in TARGETS:
            r = {"Nutrient": "%s (%s)" % (NUTRIENT[t]["name"], NUTRIENT[t]["unit"])}
            for plat, f in frames.items():
                r[plat] = f.loc[row, t + "_pred"]
            if ref_aligned is not None:
                r["Lab reference"] = ref_aligned.loc[row, t]
            table.append(r)
        st.dataframe(pd.DataFrame(table).set_index("Nutrient").style.format("{:.4f}"), width="stretch")
        st.caption("The dashed line in each panel is the laboratory reference value.")

    with c_spec:
        st.subheader("Spectrum")
        if inputs is None or not band_cols or row not in inputs.index:
            st.info("Load npk_validation_30_inputs.csv to see the spectrum and chemistry for this sample.")
        else:
            view = st.segmented_control(
                "View", ["Raw", "SNV, smoothed", "First derivative"],
                default="Raw", key="spec_view", label_visibility="collapsed")
            raw, chem = sample_input(row)
            from scipy.signal import savgol_filter
            snv = (raw - raw.mean()) / (raw.std() + 1e-8)
            if view == "SNV, smoothed":
                y, ylab = savgol_filter(snv, SG_WINDOW, SG_POLY, deriv=0, mode="interp"), "SNV units"
            elif view == "First derivative":
                y, ylab = savgol_filter(snv, SG_WINDOW, SG_POLY, deriv=1, mode="interp"), "d(SNV)/d(band)"
            else:
                y, ylab = raw, "Reflectance"
            sfig = go.Figure(go.Scattergl(x=wavelengths, y=y, mode="lines",
                                          line=dict(color="#6B4F3A", width=1.6),
                                          hovertemplate="%{x:.1f} nm<br>%{y:.5f}<extra></extra>"))
            sfig.update_xaxes(title="Wavelength (nm)")
            sfig.update_yaxes(title=ylab)
            show_fig(style_fig(sfig, 300, legend=False), key="explore_spec")
            st.caption("Computed on this computer with the same SNV and Savitzky–Golay settings "
                       "as the model. Drag to zoom, double-click to reset.")
            unit_of = {"pH": "", "Clay": " (%)", "Silt": " (%)", "Sand": " (%)", "OC": " (g/kg)"}
            st.markdown('<div class="chem">%s</div>' % "".join(
                '<div><div class="k">%s%s</div><div class="v">%.2f</div></div>' % (k, unit_of[k], chem[k])
                for k in CHEM_BASE), unsafe_allow_html=True)

# ------------------------------------------------------------
# Accuracy
# ------------------------------------------------------------
with tab_acc:
    # Research-model validation summary (separate from the small deployment check below).
    st.subheader("Main model validation — 1D CNN v3.5")
    st.markdown(
        "The primary prediction model is the **1D CNN v3.5**. The figures below are the "
        "reported coefficient-of-determination (R²) results from five-fold, country-based "
        "cross-validation on the merged **20,396-sample LUCAS dataset**."
    )

    fold_cols = st.columns(5)
    for fold_no, fold_col in enumerate(fold_cols, start=1):
        with fold_col:
            st.markdown(
                '<div style="border:1px solid rgba(128,128,128,.28);border-radius:10px;'
                'padding:12px;text-align:center;">'
                '<div style="font-size:12px;opacity:.7;">CROSS-VALIDATION</div>'
                '<div style="font-size:22px;font-weight:700;">Fold %d</div>'
                '<div style="font-size:12px;opacity:.75;">Included</div></div>' % fold_no,
                unsafe_allow_html=True
            )

    cnn_cv = pd.DataFrame([
        {"Target": "Nitrogen (N)", "R²": 0.840},
        {"Target": "Phosphorus (P)", "R²": 0.336},
        {"Target": "Potassium (K)", "R²": 0.336},
        {"Target": "Potassium (K, log1p target)", "R²": 0.546},
    ])
    cv_left, cv_right = st.columns([1, 1.35], gap="large")
    with cv_left:
        st.markdown("**Reported five-fold CV performance**")
        st.dataframe(
            cnn_cv.style.format({"R²": "{:.3f}"}),
            hide_index=True, width="stretch"
        )
    with cv_right:
        st.markdown("**Mean R² by target**")
        cv_fig = go.Figure()
        cv_fig.add_trace(go.Bar(
            x=cnn_cv["Target"], y=cnn_cv["R²"],
            text=[f"{v:.3f}" for v in cnn_cv["R²"]],
            textposition="outside",
            marker_color=["#3F7D4E", "#B07A1E", "#5A5FA8", "#8A7564"],
            hovertemplate="%{x}<br>R² = %{y:.3f}<extra></extra>"
        ))
        cv_fig.update_yaxes(title="R²", range=[0, 1])
        cv_fig.update_xaxes(title=None, tickangle=-18)
        show_fig(style_fig(cv_fig, 330, legend=False), key="cnn_cv_summary")

    st.caption(
        "The five fold cards indicate that all five cross-validation splits are part of the "
        "evaluation. The currently available result summary contains aggregate CNN scores, "
        "not the five individual fold scores; therefore fold-specific R² values are not invented. "
        "K log1p is a separately transformed-target result and should not be confused with raw-K R². "
        "Live ONNX inference remains connected to the existing fold-1 deployment export; this is "
        "separate from the five-fold research evaluation."
    )
    st.divider()
    st.subheader("Deployment-platform validation — 30-sample subset")
    st.caption(
        "The following scatter plots and platform accuracy table are calculated from the "
        "separate 30-sample deployment reference/prediction CSV files. They are not the "
        "20,396-sample CNN five-fold cross-validation results."
    )

    if ref_aligned is None:
        st.info("Load npk_validation_30_reference.csv to compare predictions with laboratory values.")
    else:
        a1, a2 = st.columns([2, 3])
        tgt = a1.segmented_control("Nutrient", list(TARGETS), default="N", key="acc_t",
                                   format_func=lambda t: NUTRIENT[t]["name"])
        plats = a2.pills("Platforms", list(frames), default=list(frames), selection_mode="multi", key="acc_p")
        tgt = tgt or "N"
        plats = plats or list(frames)[:1]
        unit = NUTRIENT[tgt]["unit"]
        y_ref = ref_aligned[tgt]

        c_sc, c_res = st.columns(2, gap="large")
        with c_sc:
            st.markdown("**Predicted against lab values**")
            fig = go.Figure()
            lo = float(min(y_ref.min(), *[frames[p][tgt + "_pred"].min() for p in plats]))
            hi = float(max(y_ref.max(), *[frames[p][tgt + "_pred"].max() for p in plats]))
            pad = (hi - lo) * 0.05
            fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines",
                                     line=dict(color="rgba(128,128,128,.6)", dash="dot"),
                                     name="Perfect agreement", hoverinfo="skip"))
            for p in plats:
                fig.add_trace(go.Scatter(
                    x=y_ref, y=frames[p][tgt + "_pred"], mode="markers", name=p,
                    marker=dict(color=PLATFORM_COLOR[p], size=10, opacity=.8,
                                line=dict(width=1, color="white")),
                    customdata=np.column_stack([ids, [point_id(i) for i in ids]]),
                    hovertemplate="Sample %{customdata[0]} (PointID %{customdata[1]})<br>"
                                  "Lab %{x:.3f}<br>Predicted %{y:.3f}<extra>" + p + "</extra>"))
            fig.update_xaxes(title="Lab reference (%s)" % unit)
            fig.update_yaxes(title="Predicted (%s)" % unit)
            event = st.plotly_chart(style_fig(fig, 420), width="stretch", config=PLOT_CONFIG,
                                    key="acc_scatter", on_select="rerun", selection_mode="points")
            st.caption("Click a point to open that sample in Explore samples.")
            try:
                pts = event.selection.points if event else []
            except AttributeError:
                pts = []
            if pts and pts[0].get("customdata") is not None:
                picked = int(float(pts[0]["customdata"][0]))
                if picked != ss["row_pick"]:
                    ss["pending_row"] = picked
                    st.rerun()
                st.success("%s is open in Explore samples." % row_label(picked))

        with c_res:
            st.markdown("**Error per sample**")
            fig = go.Figure()
            fig.add_hline(y=0, line_color="rgba(128,128,128,.6)", line_dash="dot")
            for p in plats:
                fig.add_trace(go.Bar(x=[str(i) for i in ids], y=frames[p][tgt + "_pred"] - y_ref, name=p,
                                     marker_color=PLATFORM_COLOR[p],
                                     hovertemplate="Sample %{x}<br>Error %{y:.3f}<extra>" + p + "</extra>"))
            fig.update_xaxes(title="Sample (row_index)", type="category")
            fig.update_yaxes(title="Prediction minus lab (%s)" % unit)
            fig.update_layout(barmode="group")
            show_fig(style_fig(fig, 420), key="acc_resid")

        st.subheader("Accuracy summary")
        rows = []
        for p, f in frames.items():
            for t in TARGETS:
                m = metrics(ref_aligned[t], f[t + "_pred"])
                rows.append({"Platform": p, "Nutrient": "%s (%s)" % (NUTRIENT[t]["name"], NUTRIENT[t]["unit"]), **m})
        mdf = pd.DataFrame(rows)
        styled = mdf.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.4f}", "Bias": "{:+.4f}"})
        cell_map = getattr(styled, "map", None) or styled.applymap  # pandas < 2.1 uses applymap
        st.dataframe(cell_map(r2_shade, subset=["R²"]), hide_index=True, width="stretch")
        st.download_button("Download accuracy summary (CSV)", mdf.to_csv(index=False).encode(),
                           "npk_accuracy_summary.csv", "text/csv")
        st.caption("Bias is the mean of prediction minus lab value. These are deployment-platform metrics "
                   "for the %d-sample subset only; they are separate from the 1D CNN v3.5 "
                   "five-fold cross-validation scores above."
                   % len(ids))

        worst_p = plats[0]
        err = (frames[worst_p][tgt + "_pred"] - y_ref).abs().sort_values(ascending=False).head(5)
        with st.expander("Largest %s errors on %s" % (NUTRIENT[tgt]["name"].lower(), worst_p)):
            st.dataframe(pd.DataFrame({
                "Sample": err.index, "PointID": [point_id(i) for i in err.index],
                "Lab": y_ref.loc[err.index].values,
                "Predicted": frames[worst_p].loc[err.index, tgt + "_pred"].values,
                "Absolute error": err.values}).style.format(
                {"Lab": "{:.3f}", "Predicted": "{:.3f}", "Absolute error": "{:.3f}"}),
                hide_index=True, width="stretch")

# ------------------------------------------------------------
# Platform agreement
# ------------------------------------------------------------
with tab_agree:
    if len(frames) < 2:
        st.info("Load at least two platform prediction files to compare them.")
    else:
        g1, g2 = st.columns([2, 3])
        base = g1.selectbox("Compare against", list(frames), key="agree_base")
        scale = g2.segmented_control("Difference", ["Absolute", "Relative (%)"], default="Absolute",
                                     key="agree_scale")
        others = [p for p in frames if p != base]

        summary = []
        for o in others:
            for t in TARGETS:
                a = frames[base][t + "_pred"].to_numpy(float)
                b = frames[o][t + "_pred"].to_numpy(float)
                d = np.abs(a - b)
                rel = np.divide(d, np.abs(a), out=np.full_like(d, np.nan), where=np.abs(a) > 1e-12) * 100
                summary.append({"Compared with": o,
                                "Nutrient": "%s (%s)" % (NUTRIENT[t]["name"], NUTRIENT[t]["unit"]),
                                "Mean absolute difference": d.mean(), "Max absolute difference": d.max(),
                                "Mean relative difference (%)": np.nanmean(rel),
                                "Max relative difference (%)": np.nanmax(rel)})
        sdf = pd.DataFrame(summary)
        st.dataframe(sdf.style.format({c: "{:.3e}" for c in sdf.columns[2:]}), hide_index=True, width="stretch")

        hm_cols = st.columns(len(others), gap="large")
        for col, o in zip(hm_cols, others):
            with col:
                st.markdown("**%s against %s**" % (o, base))
                z, text = [], []
                for t in TARGETS:
                    a = frames[base][t + "_pred"].to_numpy(float)
                    b = frames[o][t + "_pred"].to_numpy(float)
                    d = np.abs(a - b)
                    if scale == "Relative (%)":
                        d = np.divide(d, np.abs(a), out=np.full_like(d, np.nan), where=np.abs(a) > 1e-12) * 100
                    z.append(np.log10(np.maximum(d, 1e-12)))
                    text.append(["%.2e" % v for v in d])
                fig = go.Figure(go.Heatmap(
                    z=z, x=[str(i) for i in ids], y=[NUTRIENT[t]["name"] for t in TARGETS],
                    text=text, colorscale=[[0, "#EEF6F4"], [0.5, "#5FB3A8"], [1, "#1E4E49"]],
                    colorbar=dict(title="log10", thickness=10),
                    hovertemplate="Sample %{x}<br>%{y}<br>Difference %{text}<extra></extra>"))
                fig.update_xaxes(title="Sample (row_index)", type="category")
                fig.update_yaxes(autorange="reversed")
                show_fig(style_fig(fig, 240, legend=False), key="hm_" + o)
        st.caption("Colour is log10 of the difference, so each step is a factor of ten. "
                   "Hover a cell for the actual value.")

        st.subheader("Prediction traces")
        tt = st.segmented_control("Nutrient", list(TARGETS), default="N", key="agree_t",
                                  format_func=lambda t: NUTRIENT[t]["name"]) or "N"
        fig = go.Figure()
        if ref_aligned is not None:
            fig.add_trace(go.Scatter(x=[str(i) for i in ids], y=ref_aligned[tt], name="Lab reference",
                                     mode="markers", marker=dict(symbol="diamond-open", size=10,
                                                                  color=PLATFORM_COLOR["Reference"])))
        for p, f in frames.items():
            fig.add_trace(go.Scatter(x=[str(i) for i in ids], y=f[tt + "_pred"], name=p, mode="lines+markers",
                                     line=dict(color=PLATFORM_COLOR[p], width=2), marker=dict(size=5)))
        fig.update_xaxes(title="Sample (row_index)", type="category")
        fig.update_yaxes(title=NUTRIENT[tt]["unit"])
        fig.update_layout(hovermode="x unified")
        show_fig(style_fig(fig, 360), key="agree_trace")
        st.caption("Overlapping lines mean the platforms agree; the gap to the diamonds is model error.")

# ------------------------------------------------------------
# Performance
# ------------------------------------------------------------
with tab_perf:
    st.subheader("Recorded latency per sample")
    fig = go.Figure(go.Bar(
        x=RECORDED_BENCHMARK["Per-sample (ms)"], y=RECORDED_BENCHMARK["Platform"], orientation="h",
        marker_color=[PLATFORM_COLOR[p] for p in RECORDED_BENCHMARK["Platform"]],
        text=["%.3f ms" % v for v in RECORDED_BENCHMARK["Per-sample (ms)"]], textposition="outside",
        customdata=RECORDED_BENCHMARK[["Basis", "Extra"]].values,
        hovertemplate="%{y}<br>%{x:.3f} ms<br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(type="log", range=[0, 2.75], title="Milliseconds per sample (log scale)")
    fig.update_yaxes(autorange="reversed")
    show_fig(style_fig(fig, 240, legend=False), key="perf_rec")
    st.dataframe(RECORDED_BENCHMARK, hide_index=True, width="stretch")
    st.warning("These come from separate recorded runs with different methods: CPU figures are batch "
               "medians divided by 30, the FPGA figure is a per-sample end-to-end median including TCP. "
               "The FPGA only does spectral preprocessing, so no end-to-end speedup is claimed.")

    if stage_df is not None:
        st.subheader("FPGA-assisted path, stage by stage")
        sequence = [
            ("tcp_send_ms", "TCP send to PYNQ"),
            ("fpga_response_wait_ms", "Wait for PYNQ response"),
            ("output_decode_ms", "Decode output"),
            ("edge_correction_ms", "Edge correction"),
            ("spectral_scaling_ms", "Spectral scaling"),
            ("pls_auxiliary_ms", "PLS and auxiliary features"),
            ("onnx_total_ms", "ONNX N, P, K"),
        ]
        present = [(c, l) for c, l in sequence if c in stage_df.columns]
        if present:
            med = [float(np.median(pd.to_numeric(stage_df[c], errors="coerce"))) for c, _ in present]
            fig = go.Figure(go.Waterfall(
                orientation="h", y=[l for _, l in present] + ["End-to-end (sum)"],
                x=med + [None], measure=["relative"] * len(med) + ["total"],
                text=["%.3f" % v for v in med] + ["%.3f" % sum(med)], textposition="outside",
                connector=dict(line=dict(color="rgba(128,128,128,.4)")),
                increasing=dict(marker=dict(color="#2E8C83")), totals=dict(marker=dict(color="#2A211B"))))
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(title="Median milliseconds")
            show_fig(style_fig(fig, 380, legend=False), key="perf_wf")
            st.caption("Medians across the recorded runs, stacked in execution order. The response wait "
                       "contains the board processing, which is shown separately below.")
        board = [c for c in ("board_input_dma_wait_ms", "board_ip_start_to_done_ms",
                             "board_output_dma_wait_ms", "board_total_ms", "board_output_copy_ms")
                 if c in stage_df.columns]
        if board:
            fig = go.Figure()
            for c in board:
                fig.add_trace(go.Box(x=pd.to_numeric(stage_df[c], errors="coerce"),
                                     name=c.replace("board_", "").replace("_ms", "").replace("_", " "),
                                     marker_color="#2E8C83", boxpoints="all", jitter=.4, pointpos=0))
            fig.update_xaxes(title="Milliseconds on the board")
            show_fig(style_fig(fig, 300, legend=False), key="perf_board")
            st.caption("Input DMA and IP execution overlap, so these intervals do not add up.")
    else:
        st.info("Add npk_stage_latency_benchmark.csv to the validation folder to see the FPGA stage breakdown.")

    if latency_df is not None and {"cpu_pipeline_ms", "fpga_live_end_to_end_ms"}.issubset(latency_df.columns):
        st.subheader("Run-to-run variation")
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=latency_df["cpu_pipeline_ms"], mode="lines+markers", name="Ubuntu CPU pipeline",
                                 line=dict(color=PLATFORM_COLOR["Ubuntu CPU"])))
        fig.add_trace(go.Scatter(y=latency_df["fpga_live_end_to_end_ms"], mode="lines+markers",
                                 name="FPGA-assisted end-to-end", line=dict(color=PLATFORM_COLOR["FPGA-assisted"])))
        fig.update_xaxes(title="Run")
        fig.update_yaxes(title="Milliseconds")
        show_fig(style_fig(fig, 300), key="perf_runs")

    live = ss.get("live")
    if live is not None and len(live["rows"]):
        st.subheader("From your latest live run")
        lt = live["rows"].groupby("Engine").agg(
            Samples=("row_index", "count"),
            **{"Median compute (ms)": ("compute_ms", "median"),
               "Median round trip (ms)": ("roundtrip_ms", "median")}).reset_index()
        st.dataframe(lt.style.format({"Median compute (ms)": "{:.2f}", "Median round trip (ms)": "{:.2f}"}),
                     hide_index=True, width="stretch")
        st.caption("Single-sample live timings. Compute excludes network transfer for the Pi; "
                   "round trip is what the dashboard waited for.")

# ------------------------------------------------------------
# Live inference
# ------------------------------------------------------------
with tab_live:
    if inputs is None or not band_cols:
        st.info("Live inference needs npk_validation_30_inputs.csv and the deployment bundle path "
                "(sidebar, under Model files) so the 4,200 spectral columns can be matched.")
    else:
        live_ids = [i for i in inputs.index]
        s1, s2 = st.columns([3, 2], gap="large")
        with s1:
            engines = st.pills("Run on", list(LIVE_ENGINES), selection_mode="multi",
                               default=["Raspberry Pi"], key="live_eng")
            mode = st.segmented_control("Samples", ["One sample", "Several samples"],
                                        default="One sample", key="live_mode") or "One sample"
            if mode == "One sample":
                one = st.selectbox("Sample", live_ids, key="live_one", format_func=row_label,
                                   index=live_ids.index(ss["row_pick"]) if ss["row_pick"] in live_ids else 0)
                chosen = [one]
            else:
                pick = st.segmented_control("Which", ["All", "Range", "Pick"], default="All",
                                            key="live_which") or "All"
                if pick == "All":
                    chosen = live_ids
                elif pick == "Range":
                    a, b = st.select_slider("Rows", options=live_ids,
                                            value=(live_ids[0], live_ids[min(9, len(live_ids) - 1)]))
                    chosen = [i for i in live_ids if a <= i <= b]
                else:
                    chosen = st.multiselect("Rows", live_ids, default=live_ids[:5], format_func=row_label)
        with s2:
            custom_chem = None
            if mode == "One sample":
                _, chem0 = sample_input(chosen[0])
                with st.expander("Try different chemistry for this sample"):
                    st.caption("The spectrum stays the same. The nitrogen model uses PLS scores only, "
                               "so chemistry changes affect P and K.")
                    cc = st.columns(2)
                    edits = {}
                    for i, k in enumerate(CHEM_BASE):
                        edits[k] = cc[i % 2].number_input(k, value=float(chem0[k]), format="%.3f",
                                                          key="chem_%s_%s" % (k, chosen[0]))
                    if any(abs(edits[k] - chem0[k]) > 1e-12 for k in CHEM_BASE):
                        custom_chem = edits
                        st.caption("Using edited chemistry. Lab comparisons are hidden for this run.")

        n_jobs = len(chosen) * len(engines or [])
        run = st.button("Run %d prediction%s" % (n_jobs, "" if n_jobs == 1 else "s"), type="primary",
                        disabled=n_jobs == 0)

        if run:
            results, failures = [], []
            bar = st.progress(0.0, text="Starting")
            done = 0
            engine = None
            if any(LIVE_ENGINES[e] in ("Ubuntu CPU", "FPGA-assisted") for e in engines):
                try:
                    engine = get_engine(bundle_path, model_dir)
                except Exception as exc:
                    st.error("Could not load the local models: %s: %s" % (type(exc).__name__, exc))
            for e in engines:
                plat = LIVE_ENGINES[e]
                if plat != "Raspberry Pi CPU" and engine is None:
                    failures.append((e, "-", "Local models not loaded"))
                    done += len(chosen)
                    continue
                if plat == "Raspberry Pi CPU":
                    try:
                        h = http_json(pi_url.rstrip("/") + "/health", timeout=8)
                        if h.get("status") != "ok":
                            raise RuntimeError("Health check returned %s" % h)
                    except Exception as exc:
                        failures.append((e, "-", "Pi unreachable: %s" % exc))
                        done += len(chosen)
                        bar.progress(done / n_jobs, text="Raspberry Pi unreachable")
                        continue
                for r in chosen:
                    raw, chem = sample_input(r)
                    if custom_chem is not None:
                        chem = custom_chem
                    try:
                        t0 = time.perf_counter()
                        if plat == "Raspberry Pi CPU":
                            pred, tm = pi_predict(pi_url, raw, chem)
                        elif plat == "FPGA-assisted":
                            p, tm = engine.predict_fpga(raw, chem, get_fpga_client(fpga_host, int(fpga_port)))
                            pred = {t: float(p[t][0]) for t in TARGETS}
                        else:
                            p, tm = engine.predict_cpu(raw.reshape(1, -1), [chem])
                            pred = {t: float(p[t][0]) for t in TARGETS}
                        tm.setdefault("roundtrip_ms", (time.perf_counter() - t0) * 1000.0)
                        results.append({"Engine": plat, "row_index": int(r),
                                        **{t + "_pred": pred[t] for t in TARGETS}, **tm})
                    except Exception as exc:
                        failures.append((e, r, "%s: %s" % (type(exc).__name__, exc)))
                        if plat == "FPGA-assisted" and isinstance(exc, TimeoutError):
                            done += len(chosen) - chosen.index(r) - 1
                            break
                        if plat == "FPGA-assisted" and len([f for f in failures if f[0] == e]) >= 3:
                            failures.append((e, "-", "Stopped after three FPGA failures"))
                            done += len(chosen) - chosen.index(r) - 1
                            break
                    done += 1
                    bar.progress(min(done / n_jobs, 1.0), text="%s: sample %s" % (e, r))
            bar.empty()
            ss["live"] = {"rows": pd.DataFrame(results), "failures": failures, "custom": custom_chem is not None,
                          "time": time.strftime("%H:%M:%S")}

        live = ss.get("live")
        if live is not None:
            res = live["rows"]
            for e, r, msg in live["failures"]:
                st.error("%s, sample %s: %s" % (e, r, msg))
            if len(res):
                st.divider()
                st.subheader("Results from %s" % live["time"])
                rows_run = sorted(res["row_index"].unique())
                show_ref = ref is not None and not live["custom"]

                if len(rows_run) == 1:
                    r = rows_run[0]
                    st.caption(row_label(r) + (" with edited chemistry" if live["custom"] else ""))
                    cols = st.columns(3, gap="medium")
                    for col, t in zip(cols, TARGETS):
                        n = NUTRIENT[t]
                        trs = []
                        for _, rr in res.iterrows():
                            trs.append('<tr><td><span class="dot" style="background:%s"></span> %s</td>'
                                       '<td class="v">%.4f</td></tr>'
                                       % (PLATFORM_COLOR[rr["Engine"]], rr["Engine"], rr[t + "_pred"]))
                        if show_ref and r in ref.index:
                            trs.append('<tr class="ref"><td>Lab reference</td><td class="v">%.4f</td></tr>'
                                       % ref.loc[r, t])
                        col.markdown('<div class="ncard" style="--nc:%s"><span class="t">%s</span>'
                                     '<span class="u">%s</span><table>%s</table></div>'
                                     % (n["color"], n["name"], n["unit"], "".join(trs)), unsafe_allow_html=True)
                    if not live["custom"]:
                        chk = []
                        for _, rr in res.iterrows():
                            p = rr["Engine"]
                            if p in frames and r in frames[p].index:
                                d = max(abs(rr[t + "_pred"] - frames[p].loc[r, t + "_pred"]) for t in TARGETS)
                                chk.append("%s: largest difference from its validation file is %.2e" % (p, d))
                        if chk:
                            st.caption(". ".join(chk) + ".")
                else:
                    tt = st.segmented_control("Nutrient", list(TARGETS), default="N", key="live_t",
                                              format_func=lambda t: NUTRIENT[t]["name"]) or "N"
                    fig = go.Figure()
                    xs = [str(i) for i in rows_run]
                    if show_ref:
                        fig.add_trace(go.Scatter(x=xs, y=ref.reindex(rows_run)[tt], name="Lab reference",
                                                 mode="markers", marker=dict(symbol="diamond-open", size=10,
                                                                              color=PLATFORM_COLOR["Reference"])))
                    for p, g in res.groupby("Engine"):
                        g = g.set_index("row_index").reindex(rows_run)
                        fig.add_trace(go.Scatter(x=xs, y=g[tt + "_pred"], name=p + " (live)",
                                                 mode="lines+markers", line=dict(color=PLATFORM_COLOR[p])))
                    fig.update_xaxes(title="Sample (row_index)", type="category")
                    fig.update_yaxes(title=NUTRIENT[tt]["unit"])
                    fig.update_layout(hovermode="x unified")
                    show_fig(style_fig(fig, 360), key="live_trace")
                    if show_ref:
                        mrows = []
                        for p, g in res.groupby("Engine"):
                            g = g.set_index("row_index")
                            for t in TARGETS:
                                m = metrics(ref.reindex(g.index)[t], g[t + "_pred"])
                                mrows.append({"Engine": p, "Nutrient": NUTRIENT[t]["name"], **m})
                        st.dataframe(pd.DataFrame(mrows).style.format(
                            {"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.4f}", "Bias": "{:+.4f}"}),
                            hide_index=True, width="stretch")

                with st.expander("All live results and timings"):
                    st.dataframe(res, hide_index=True, width="stretch")

                st.markdown("**Download**")
                dl = st.columns(4)
                slug = {"Ubuntu CPU": "ubuntu_cpu", "Raspberry Pi CPU": "pi_cpu", "FPGA-assisted": "fpga"}
                for i, (p, g) in enumerate(res.groupby("Engine")):
                    dl[i % 3].download_button(
                        "%s CSV" % p.replace(" CPU", ""), to_platform_csv(g.set_index("row_index").sort_index()),
                        "live_%s_predictions.csv" % slug[p], "text/csv", key="dl_" + slug[p],
                        width="stretch")
                dl[3].download_button("Details and timings", res.to_csv(index=False).encode(),
                                      "live_run_details.csv", "text/csv", key="dl_all", width="stretch")
                st.caption("Prediction files use the validation format: K_pred, N_pred, P_pred, row_index.")

st.divider()
st.caption("Reads validation CSVs and calls the existing Pi and PYNQ servers. It does not change the models, "
           "the deployment bundle, the inference scripts or the FPGA bitstream.")

