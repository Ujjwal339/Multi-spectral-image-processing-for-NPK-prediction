#!/usr/bin/env python3
"""HTTP API for validated Raspberry Pi 3 soil NPK ONNX inference.

GET /health
POST /predict
Single sample JSON:
{"spectra":[4200 numbers],"chemistry":{"pH":6.2,"Clay":20,"Silt":35,"Sand":40,"OC":2.1}}
Batch JSON:
{"spectra":[[4200 numbers],...],"chemistry":[{...},{...}]}

Uses ~/soil_npk/npk_fold1_deployment_bundle.joblib and
~/soil_npk/models/npk_{n,p,k}_fold1.onnx. It reproduces the preprocessing
used by validate_30.py; it does not use zero-filled auxiliary vectors.
"""
import json
import logging
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path.home() / "soil_npk"
BUNDLE_PATH = Path(os.getenv("NPK_BUNDLE", str(ROOT / "npk_fold1_deployment_bundle.joblib")))
MODEL_DIR = Path(os.getenv("NPK_MODEL_DIR", str(ROOT / "models")))
HOST = os.getenv("NPK_HOST", "0.0.0.0")
PORT = int(os.getenv("NPK_PORT", "8765"))
TARGETS = ("N", "P", "K")
CHEM_BASE = ("pH", "Clay", "Silt", "Sand", "OC")
N_BANDS = 4200
MAX_BODY = 8 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("soil-npk-api")


def norm(value):
    return str(value).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def resolve_columns(frame, expected, label):
    lookup = {}
    for col in frame.columns:
        key = norm(col)
        if key in lookup:
            raise ValueError("Ambiguous duplicate %s column: %s" % (label, key))
        lookup[key] = col
    missing = [x for x in expected if norm(x) not in lookup]
    if missing:
        raise ValueError("%s columns missing: %s" % (label, missing))
    return [lookup[norm(x)] for x in expected]


def chemistry_frame(rows, feature_columns):
    base = pd.DataFrame(rows)
    cols = resolve_columns(base, CHEM_BASE, "Chemistry")
    base = base.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    base.columns = CHEM_BASE
    ph, clay, silt, sand, oc = [base[x].to_numpy(dtype=np.float64) for x in CHEM_BASE]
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
    unknown = [x for x in feature_columns if x not in f]
    if unknown:
        raise ValueError("Unknown bundle chemistry features: %s" % unknown)
    return pd.DataFrame({x: f[x] for x in feature_columns}, columns=feature_columns)


class NPKEngine:
    def __init__(self):
        if not BUNDLE_PATH.is_file():
            raise FileNotFoundError("Bundle not found: %s" % BUNDLE_PATH)
        self.bundle = joblib.load(str(BUNDLE_PATH))
        self.prep = self.bundle["preprocessing"]
        self.band_cols = list(self.bundle["band_cols"])
        if len(self.band_cols) != N_BANDS:
            raise ValueError("Deployment bundle must contain exactly 4200 band columns.")
        self.sessions = {}
        for target in TARGETS:
            path = MODEL_DIR / ("npk_%s_fold1.onnx" % target.lower())
            if not path.is_file():
                raise FileNotFoundError("ONNX model not found: %s" % path)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            names = {x.name for x in session.get_inputs()}
            if not {"spectra", "auxiliary"}.issubset(names):
                raise RuntimeError("%s model has unexpected inputs: %s" % (target, names))
            self.sessions[target] = session
        log.info("Loaded deployment bundle %s and N/P/K ONNX models",
                 self.bundle.get("version", "unknown"))

    def predict(self, spectra_rows, chemistry_rows):
        raw = np.asarray(spectra_rows, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.ndim != 2 or raw.shape[1] != N_BANDS:
            raise ValueError("Each spectrum must contain exactly 4200 numeric bands.")
        if isinstance(chemistry_rows, dict):
            chemistry_rows = [chemistry_rows]
        if not isinstance(chemistry_rows, list) or len(chemistry_rows) != len(raw):
            raise ValueError("Supply one chemistry object per spectrum.")

        chem = chemistry_frame(chemistry_rows, self.prep["chem_columns"])
        chem = self.prep["chem_imputer"].transform(chem)
        chem = self.prep["chem_scaler"].transform(chem).astype(np.float32)

        medians = np.asarray(self.prep["band_medians"], dtype=np.float64).reshape(1, -1)
        raw = np.where(np.isfinite(raw), raw, medians)
        mean = raw.mean(axis=1, keepdims=True)
        std = np.sqrt(((raw - mean) ** 2).mean(axis=1, keepdims=True))
        snv = (raw - mean) / (std + 1e-8)

        cfg = self.bundle["spectral_preprocessing"]
        smooth = savgol_filter(snv, int(cfg["savgol_window"]),
                               int(cfg["savgol_polyorder"]), deriv=0,
                               delta=1.0, axis=1, mode="interp")
        deriv = savgol_filter(snv, int(cfg["savgol_window"]),
                              int(cfg["savgol_polyorder"]), deriv=1,
                              delta=1.0, axis=1, mode="interp")
        smooth = self.prep["spectral_scalers"][0].transform(smooth.astype(np.float32))
        deriv = self.prep["spectral_scalers"][1].transform(deriv.astype(np.float32))
        spectra = np.stack((smooth, deriv), axis=1).astype(np.float32)

        flat = np.concatenate((spectra[:, 0, :], spectra[:, 1, :]), axis=1).astype(np.float32)
        aux = {}
        expected = {"N": 20, "P": 40, "K": 40}
        for target in TARGETS:
            scores = self.prep["pls_models"][target].transform(flat)
            scores = self.prep["pls_scalers"][target].transform(scores).astype(np.float32)
            aux[target] = scores if target == "N" else np.concatenate((chem, scores), axis=1).astype(np.float32)
            if aux[target].shape != (len(raw), expected[target]):
                raise ValueError("%s auxiliary shape mismatch: %s" % (target, aux[target].shape))

        results = {}
        for target in TARGETS:
            pred = self.sessions[target].run(None, {
                "spectra": spectra, "auxiliary": aux[target]
            })[0]
            x = np.asarray(pred, dtype=np.float64).reshape(-1)
            info = self.bundle["targets"][target]
            if target == "K" and info.get("k_inverse_transform_clip_standardized") is not None:
                lo, hi = info["k_inverse_transform_clip_standardized"]
                x = np.clip(x, float(lo), float(hi))
            x = x * float(info["target_std"]) + float(info["target_mean"])
            if info["target_transform"] == "log1p":
                x = np.expm1(x)
            elif info["target_transform"] != "raw":
                raise ValueError("Unsupported target transform: " + str(info["target_transform"]))
            if target in ("N", "K"):
                x = np.maximum(x, 0.0)
            results[target] = x
        return results


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    server_version = "SoilNPKPi/1.0"

    def send_json(self, status, data):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json(200, {"ok": True})

    def do_GET(self):
        if self.path.rstrip("/") != "/health":
            return self.send_json(404, {"error": "Not found"})
        self.send_json(200, {
            "status": "ok", "service": "soil-npk-pi",
            "bundle_version": str(ENGINE.bundle.get("version", "unknown")),
            "models": list(TARGETS), "spectral_bands": N_BANDS,
            "device": "Raspberry Pi CPU / ONNX Runtime"
        })

    def do_POST(self):
        if self.path.rstrip("/") != "/predict":
            return self.send_json(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > MAX_BODY:
                raise ValueError("Request body empty or larger than 8 MB.")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if "spectra" not in payload or "chemistry" not in payload:
                raise ValueError("JSON must include spectra and chemistry.")
            start = time.perf_counter()
            pred = ENGINE.predict(payload["spectra"], payload["chemistry"])
            elapsed = (time.perf_counter() - start) * 1000.0
            count = len(pred["N"])
            self.send_json(200, {
                "status": "ok", "count": count,
                "predictions": [
                    {"N": float(pred["N"][i]), "P": float(pred["P"][i]), "K": float(pred["K"][i])}
                    for i in range(count)
                ],
                "timing_ms": {
                    "inference_total": float(elapsed),
                    "inference_per_sample": float(elapsed / count)
                },
                "device": "Raspberry Pi CPU / ONNX Runtime"
            })
            log.info("Predicted %d sample(s) in %.2f ms", count, elapsed)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"status": "error", "error": str(exc)})
        except Exception as exc:
            log.exception("Prediction request failed")
            self.send_json(500, {"status": "error", "error": "%s: %s" % (type(exc).__name__, exc)})

    def log_message(self, fmt, *args):
        log.info("%s - %s", self.address_string(), fmt % args)


def main():
    global ENGINE
    ENGINE = NPKEngine()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("Soil NPK API listening on %s:%d", HOST, PORT)
    log.info("Check: http://<PI-IP>:%d/health", PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Server stopped by keyboard interrupt.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
