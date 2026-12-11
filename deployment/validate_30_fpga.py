#!/usr/bin/env python3
"""Run 30-row live PYNQ-Z2 FPGA-assisted NPK validation.

Uses the existing NPK2 TCP protocol and deployment bundle. Does not modify
models, bundle, bitstream, or the existing integration scripts.
"""
import argparse, json, socket, struct, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

N_BANDS = 4200
SG_WINDOW = 21
SG_HALF = SG_WINDOW // 2
HOST = "192.168.2.99"
PORT = 5001
MAGIC = b"NPK2"
HEADER_BYTES = 24

def norm(s):
    return str(s).strip().lower().replace(" ", "").replace("_", "").replace("-", "")

def recv_exact(sock, n):
    chunks, got = [], 0
    while got < n:
        b = sock.recv(n-got)
        if not b:
            raise ConnectionError("PYNQ server closed the TCP connection")
        chunks.append(b); got += len(b)
    return b"".join(chunks)

def chemistry_features(row, chem_lookup, columns, prep):
    vals = {}
    for key in ("pH", "Clay", "Silt", "Sand", "OC"):
        col = chem_lookup.get(norm(key))
        if col is None:
            raise KeyError(f"Input is missing chemistry column {key}")
        v = pd.to_numeric(row[col], errors="coerce")
        if not np.isfinite(v):
            raise ValueError(f"Invalid {key} at input row")
        vals[key] = float(v)
    ph, clay, silt, sand, oc = (vals[k] for k in ("pH","Clay","Silt","Sand","OC"))
    f = {
        "pH": ph, "Clay": clay, "Silt": silt, "Sand": sand, "OC": oc,
        "Clay_pH": clay*ph,
        "CEC_proxy": 0.5*clay + 2.0*oc,
        "Texture_Index": (clay+silt)/2.0,
        "P_Buffer_Index": clay*ph,
        "OC_Clay_Ratio": oc/(clay+1.0),
        "Soil_Reactivity": ph*oc,
        "Clay_OC_Product": clay*oc,
        "Texture_Reactivity": clay+silt,
        "K_Exchangeable_Proxy": clay*ph*0.1,
        "K_Weathering_Index": sand/(clay+1.0),
    }
    df = pd.DataFrame([[f[c] for c in columns]], columns=columns)
    return np.asarray(prep["chem_scaler"].transform(prep["chem_imputer"].transform(df)), dtype=np.float32)

def inverse_target(target, pred, target_info):
    info = target_info[target]
    value = float(np.asarray(pred).reshape(-1)[0])
    if target == "K":
        clip = info.get("k_inverse_transform_clip_standardized")
        if clip is not None:
            value = float(np.clip(value, clip[0], clip[1]))
    value = value*float(info["target_std"]) + float(info["target_mean"])
    transform = info["target_transform"]
    if transform == "log1p":
        value = float(np.expm1(value))
    elif transform != "raw":
        raise ValueError(f"Unknown target transform: {transform}")
    if target in ("N","K"):
        value = max(0.0, value)
    return value

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="npk_validation_30_inputs.csv")
    ap.add_argument("--bundle", default="onnx_export/npk_fold1_deployment_bundle.joblib")
    ap.add_argument("--onnx-dir", default="onnx_export")
    ap.add_argument("--output", default="fpga_30_predictions.csv")
    ap.add_argument("--timing", default="fpga_30_timing.csv")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--max-rows", type=int, default=30)
    args = ap.parse_args()

    input_path = Path(args.input).expanduser()
    bundle_path = Path(args.bundle).expanduser()
    onnx_dir = Path(args.onnx_dir).expanduser()
    out_path = Path(args.output).expanduser()
    timing_path = Path(args.timing).expanduser()

    data = pd.read_csv(input_path)
    if len(data) < 1:
        raise ValueError("Input CSV is empty")
    data = data.iloc[:args.max_rows].copy()

    bundle = joblib.load(bundle_path)
    prep = bundle["preprocessing"]
    target_info = bundle["targets"]

    # Prefer the exact saved spectral column order from the deployment bundle.
    band_cols = prep.get("band_cols")
    if band_cols is None:
        # Validation input contains 4200 spectral bands plus five chemistry columns.
        excluded = {norm(x) for x in ("pH","Clay","Silt","Sand","OC","PointID","N","P","K")}
        candidates = [c for c in data.columns if norm(c) not in excluded]
        if len(candidates) != N_BANDS:
            raise ValueError(f"Could not identify 4200 spectral columns; found {len(candidates)}")
        band_cols = candidates
    missing = [c for c in band_cols if c not in data.columns]
    if missing:
        raise KeyError(f"Missing {len(missing)} spectral columns; first: {missing[:5]}")
    if len(band_cols) != N_BANDS:
        raise ValueError(f"Bundle spectral schema has {len(band_cols)} bands, expected {N_BANDS}")

    chem_lookup = {norm(c): c for c in data.columns}
    chem_columns = prep["chem_columns"]

    sessions = {}
    for target in ("N","P","K"):
        path = onnx_dir / f"npk_{target.lower()}_fold1.onnx"
        if not path.is_file():
            raise FileNotFoundError(path)
        sessions[target] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    print(f"Loaded {len(data)} samples; bundle={bundle.get('version','unknown')}")
    print(f"Connecting to PYNQ-Z2 at {args.host}:{args.port} ...")
    rows, timing_rows = [], []
    wall_start = time.perf_counter()
    with socket.create_connection((args.host,args.port), timeout=30.0) as sock:
        sock.settimeout(30.0)
        for idx, (_, row) in enumerate(data.iterrows()):
            t0 = time.perf_counter()
            raw = pd.to_numeric(row[band_cols], errors="coerce").to_numpy(dtype=np.float32)
            if raw.size != N_BANDS or not np.all(np.isfinite(raw)):
                raise ValueError(f"Invalid spectral data in sample {idx}")
            chem = chemistry_features(row, chem_lookup, chem_columns, prep)

            # Live NPK2 request: 4200 float32; response header + 2x4200 float32.
            payload = np.ascontiguousarray(raw, dtype=np.float32).tobytes()
            send0 = time.perf_counter()
            sock.sendall(payload)
            send1 = time.perf_counter()
            header = recv_exact(sock, HEADER_BYTES)
            magic, in_dma, ip_done, out_dma, board_total, copy_us = struct.unpack("!4sIIIII", header)
            if magic != MAGIC:
                raise RuntimeError("Unexpected PYNQ protocol; expected NPK2")
            response = recv_exact(sock, 2*N_BANDS*4)
            recv1 = time.perf_counter()
            out = np.frombuffer(response, dtype=np.float32).copy()
            smooth, deriv = out[:N_BANDS], out[N_BANDS:]

            # Match training's SciPy mode='interp' at the 10-band boundaries.
            # CPU edge correction uses the same raw spectrum, not a second FPGA call.
            from scipy.signal import savgol_filter
            x = raw.astype(np.float64)
            mu = np.mean(x); sd = np.sqrt(np.mean((x-mu)**2))
            snv = (x-mu)/(sd+1e-8)
            cpu_smooth = savgol_filter(snv, SG_WINDOW, 2, deriv=0, delta=1.0, mode="interp")
            cpu_deriv = savgol_filter(snv, SG_WINDOW, 2, deriv=1, delta=1.0, mode="interp")
            smooth[:SG_HALF] = cpu_smooth[:SG_HALF]
            smooth[-SG_HALF:] = cpu_smooth[-SG_HALF:]
            deriv[:SG_HALF] = cpu_deriv[:SG_HALF]
            deriv[-SG_HALF:] = cpu_deriv[-SG_HALF:]

            s0 = time.perf_counter()
            sm_scaled = prep["spectral_scalers"][0].transform(smooth.astype(np.float32).reshape(1,-1))
            dv_scaled = prep["spectral_scalers"][1].transform(deriv.astype(np.float32).reshape(1,-1))
            spectra = np.stack([sm_scaled[0],dv_scaled[0]],axis=0)[None,:,:].astype(np.float32)
            scale_ms = (time.perf_counter()-s0)*1000

            p0 = time.perf_counter()
            combined = np.concatenate([spectra[:,0,:],spectra[:,1,:]],axis=1).astype(np.float32)
            aux = {}
            for target in ("N","P","K"):
                scores = prep["pls_models"][target].transform(combined)
                scores = np.asarray(prep["pls_scalers"][target].transform(scores),dtype=np.float32)
                aux[target] = scores if target == "N" else np.concatenate([chem,scores],axis=1).astype(np.float32)
            pls_ms = (time.perf_counter()-p0)*1000

            inf0 = time.perf_counter()
            pred = {}
            for target in ("N","P","K"):
                result = sessions[target].run(["prediction"], {
                    "spectra": spectra,
                    "auxiliary": aux[target],
                })[0]
                pred[target] = inverse_target(target,result,target_info)
            onnx_ms = (time.perf_counter()-inf0)*1000
            total_ms = (time.perf_counter()-t0)*1000

            record = {"row_index": idx, "N_pred": pred["N"], "P_pred": pred["P"], "K_pred": pred["K"]}
            if "PointID" in data.columns:
                record["PointID"] = row["PointID"]
            rows.append(record)
            timing_rows.append({
                "row_index": idx,
                "tcp_send_ms": (send1-send0)*1000,
                "tcp_roundtrip_ms": (recv1-send0)*1000,
                "board_input_dma_wait_ms": in_dma/1000,
                "board_ip_start_to_done_ms": ip_done/1000,
                "board_output_dma_wait_ms": out_dma/1000,
                "board_total_ms": board_total/1000,
                "board_output_copy_ms": copy_us/1000,
                "spectral_scaling_ms": scale_ms,
                "pls_auxiliary_ms": pls_ms,
                "onnx_ms": onnx_ms,
                "sample_total_ms": total_ms,
            })
            print(f"Sample {idx+1:02d}/{len(data)} | N={pred['N']:.6f} P={pred['P']:.6f} K={pred['K']:.6f} | {total_ms:.2f} ms")

    predictions = pd.DataFrame(rows)
    timings = pd.DataFrame(timing_rows)
    predictions.to_csv(out_path,index=False)
    timings.to_csv(timing_path,index=False)
    wall_ms = (time.perf_counter()-wall_start)*1000
    print("\nSaved predictions:",out_path.resolve())
    print("Saved timings:",timing_path.resolve())
    print(f"Total wall time: {wall_ms:.3f} ms")
    print(f"Mean per sample: {timings.sample_total_ms.mean():.3f} ms")
    print(f"Median per sample: {timings.sample_total_ms.median():.3f} ms")
    print(f"Median board processing: {timings.board_total_ms.median():.3f} ms")

if __name__ == "__main__":
    main()
