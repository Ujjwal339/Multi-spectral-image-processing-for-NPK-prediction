import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent
PIPELINE_PATH = ROOT / "FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt"
TARGETS = ("N", "P", "K")
BASE_CHEM = ["pH", "Clay", "Silt", "Sand", "OC"]
DEVICE = torch.device("cpu")

st.set_page_config(page_title="Soil NPK CNN Predictor", page_icon="🌱", layout="wide")


# Architecture copied from the supplied training script.
class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=5, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.net(x))


class TargetCNN(nn.Module):
    def __init__(self, aux_size, output_size=1, bounded_output=False, output_bound=3.5):
        super().__init__()
        self.bounded_output = bool(bounded_output)
        self.output_bound = float(output_bound)
        self.spec_net = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            ResidualBlock(32, kernel=5, dropout=0.05),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            ResidualBlock(64, kernel=5, dropout=0.05),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            ResidualBlock(128, kernel=3, dropout=0.05),
            nn.AdaptiveAvgPool1d(16), nn.Flatten(),
            nn.Linear(128 * 16, 256), nn.ReLU(inplace=True), nn.Dropout(0.25),
        )
        self.aux_net = nn.Sequential(
            nn.Linear(aux_size, 96), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(96, 48), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(256 + 48, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.25), nn.Linear(128, output_size),
        )

    def forward(self, spec, aux):
        out = self.head(torch.cat([self.spec_net(spec), self.aux_net(aux)], dim=1))
        if self.bounded_output:
            out = torch.tanh(out) * self.output_bound
        return out


def normalize_band(value):
    try:
        return f"{float(str(value).strip()):g}"
    except (TypeError, ValueError):
        return str(value).strip()


def make_chem_features(df):
    d = df.copy()
    for col in BASE_CHEM:
        if col not in d.columns:
            d[col] = np.nan
    d["Clay_pH"] = d["Clay"] * d["pH"]
    d["CEC_proxy"] = d["Clay"] * 0.5 + d["OC"] * 2.0
    d["Texture_Index"] = (d["Clay"] + d["Silt"]) / 2.0
    d["P_Buffer_Index"] = d["Clay"] * d["pH"]
    d["OC_Clay_Ratio"] = d["OC"] / (d["Clay"] + 1.0)
    d["Soil_Reactivity"] = d["pH"] * d["OC"]
    d["Clay_OC_Product"] = d["Clay"] * d["OC"]
    d["Texture_Reactivity"] = d["Clay"] + d["Silt"]
    d["K_Exchangeable_Proxy"] = d["Clay"] * d["pH"] * 0.1
    d["K_Weathering_Index"] = d["Sand"] / (d["Clay"] + 1.0)
    cols = BASE_CHEM + [
        "Clay_pH", "CEC_proxy", "Texture_Index", "P_Buffer_Index",
        "OC_Clay_Ratio", "Soil_Reactivity", "Clay_OC_Product",
        "Texture_Reactivity", "K_Exchangeable_Proxy", "K_Weathering_Index",
    ]
    cols = [c for c in cols if c in d.columns and d[c].notna().any()]
    if not cols:
        raise ValueError("No chemistry features available.")
    return d[cols].replace([np.inf, -np.inf], np.nan)


def read_uploaded_csv(uploaded, band_cols):
    df = pd.read_csv(uploaded)
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    actual = {}
    for col in df.columns:
        key = normalize_band(col)
        if key in actual:
            raise ValueError(f"Duplicate wavelength column after normalization: {key}")
        actual[key] = col
    missing = [b for b in band_cols if normalize_band(b) not in actual]
    if missing:
        raise ValueError(
            f"CSV is missing {len(missing)} trained spectral columns. "
            f"First missing columns: {missing[:12]}"
        )
    ordered = [actual[normalize_band(b)] for b in band_cols]
    spectra = df.loc[:, ordered].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    return df, spectra


def preprocess_spectra_for_fold(raw, prep, pipeline):
    medians = np.asarray(prep["band_medians"], dtype=np.float32).reshape(1, -1)
    x = np.asarray(raw, dtype=np.float32).copy()
    invalid = ~np.isfinite(x)
    if invalid.any():
        x[invalid] = np.broadcast_to(medians, x.shape)[invalid]

    sp_meta = pipeline.get("spectral_preprocessing", {})
    window = int(sp_meta.get("savgol_window", 21))
    poly = int(sp_meta.get("savgol_polyorder", 2))

    mean = x.mean(axis=1, keepdims=True)
    std = np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    snv = (x - mean) / std
    smooth = savgol_filter(snv, window, poly, deriv=0, axis=1).astype(np.float32)
    deriv = savgol_filter(snv, window, poly, deriv=1, axis=1).astype(np.float32)
    channels = np.stack([smooth, deriv], axis=1).astype(np.float32)

    scaled = np.empty_like(channels, dtype=np.float32)
    for channel in range(2):
        scaled[:, channel, :] = prep["spectral_scalers"][channel].transform(
            channels[:, channel, :]
        ).astype(np.float32)

    pls_matrix = np.concatenate([scaled[:, 0, :], scaled[:, 1, :]], axis=1)
    return scaled, pls_matrix


def prepare_aux(target, prep, pls_matrix, chem_features, input_mode):
    scores = prep["pls_models"][target].transform(pls_matrix)
    scores = prep["pls_scalers"][target].transform(scores).astype(np.float32)
    if input_mode == "chemistry" and target in ("P", "K"):
        chem = chem_features.reindex(columns=prep["chem_columns"])
        chem_imp = prep["chem_imputer"].transform(chem)
        chem_scaled = prep["chem_scaler"].transform(chem_imp).astype(np.float32)
        return np.concatenate([chem_scaled, scores], axis=1).astype(np.float32)
    return scores


def invert_output(pred_std, artifact, target):
    pred_std = np.asarray(pred_std, dtype=np.float64).reshape(-1)
    if target == "K":
        pred_std = np.clip(pred_std, -4.0, 4.0)
    transformed = pred_std * float(artifact["target_std"]) + float(artifact["target_mean"])
    transform = str(artifact.get("target_transform", "raw")).lower()
    if transform == "log1p":
        transformed = np.clip(transformed, 0.0, 80.0)
        return np.expm1(transformed)
    if transform in ("raw", "none", ""):
        return np.maximum(transformed, 0.0)
    raise ValueError(f"Unsupported {target} target transform: {transform}")


def run_ensemble(raw, df, pipeline):
    mode = str(pipeline.get("input_mode", "unknown")).lower()
    chem_features = make_chem_features(df) if mode == "chemistry" else None
    fold_predictions = {target: [] for target in TARGETS}

    for fold in pipeline["models_by_fold"]:
        prep = fold["preprocessing"]
        spec, pls_matrix = preprocess_spectra_for_fold(raw, prep, pipeline)

        for target in TARGETS:
            aux = prepare_aux(target, prep, pls_matrix, chem_features, mode)
            artifact = fold["models"][target]
            model = TargetCNN(
                aux_size=int(artifact["aux_size"]),
                bounded_output=(target == "K"),
                output_bound=3.5,
            )
            model.load_state_dict(artifact["state_dict"])
            model.eval()

            with torch.no_grad():
                pred_std = model(
                    torch.from_numpy(spec),
                    torch.from_numpy(aux)
                ).squeeze(1).numpy()

            fold_predictions[target].append(
                invert_output(pred_std, artifact, target)
            )

    results = {}
    for target in TARGETS:
        arr = np.stack(fold_predictions[target], axis=0)
        results[target] = {
            "folds": arr,
            "mean": arr.mean(axis=0),
            "std": arr.std(axis=0),
        }
    return results, mode


@st.cache(allow_output_mutation=True)
def load_pipeline(path, mtime):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "models_by_fold" not in obj:
        raise ValueError("The selected .pt file is not the expected full pipeline.")
    return obj


st.title("🌱 Soil NPK Prediction — CNN v3.5")
st.caption("Inference on your Ubuntu laptop using the saved PyTorch training pipeline.")

if not PIPELINE_PATH.is_file():
    st.error(f"Pipeline file not found: {PIPELINE_PATH}")
    st.info("Place FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt beside app.py.")
    st.stop()

try:
    pipeline = load_pipeline(str(PIPELINE_PATH), PIPELINE_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load pipeline: {exc}")
    st.stop()

band_cols = pipeline.get("band_cols", [])
if len(band_cols) != 4200:
    st.error(f"Expected 4,200 wavelength columns in pipeline; found {len(band_cols)}.")
    st.stop()

mode = str(pipeline.get("input_mode", "unknown")).lower()
fold_count = len(pipeline.get("models_by_fold", []))

a, b, c = st.columns(3)
a.metric("Spectral bands", "4,200")
b.metric("Training input mode", mode)
c.metric("Fold models", fold_count)

if mode == "chemistry":
    st.warning(
        "Chemistry mode: P and K require pH, Clay, Silt, Sand and OC. "
        "N uses spectral/PLS features only."
    )
elif mode == "spectra_only":
    st.success("Spectra-only mode: no chemistry measurements are required.")
else:
    st.error(f"Unrecognized pipeline input mode: {mode}")
    st.stop()

uploaded = st.file_uploader(
    "Upload a CSV containing one or more samples",
    type=["csv"],
    help="Include all 4,200 wavelength columns. Chemistry mode also needs pH, Clay, Silt, Sand and OC."
)

if uploaded is not None:
    try:
        df, raw = read_uploaded_csv(uploaded, band_cols)
        st.write(f"Samples: **{len(df)}** | Spectral array: **{raw.shape}**")
        st.dataframe(df.head(5), use_container_width=True)

        if mode == "chemistry":
            aliases = {
                "pH": ["pH", "ph", "PH"],
                "Clay": ["Clay", "clay"],
                "Silt": ["Silt", "silt"],
                "Sand": ["Sand", "sand"],
                "OC": ["OC", "oc", "OrganicCarbon", "organic_carbon", "Organic Carbon"],
            }
            chem_df = df.copy()
            for canonical, options in aliases.items():
                found = next((x for x in options if x in chem_df.columns), None)
                if found is not None:
                    chem_df[canonical] = pd.to_numeric(chem_df[found], errors="coerce")
            missing = [x for x in BASE_CHEM if x not in chem_df.columns]
            if missing:
                st.error(f"Missing chemistry columns required by this model: {missing}")
                st.stop()
            if chem_df[BASE_CHEM].isna().any().any():
                st.error("Chemistry columns contain missing or non-numeric values.")
                st.stop()
        else:
            chem_df = df

        if st.button("Run NPK prediction", type="primary"):
            with st.spinner("Applying fold-specific preprocessing and running CNN models..."):
                start = time.perf_counter()
                results, _ = run_ensemble(raw, chem_df, pipeline)
                elapsed_ms = (time.perf_counter() - start) * 1000.0

            out = pd.DataFrame()
            if "PointID" in df.columns:
                out["PointID"] = df["PointID"].astype(str)
            else:
                out["Sample"] = [f"Sample {i+1}" for i in range(len(df))]

            for target in TARGETS:
                out[f"{target}_prediction"] = results[target]["mean"]
                out[f"{target}_fold_std"] = results[target]["std"]

            st.subheader("NPK prediction results")
            st.dataframe(out, use_container_width=True)

            if len(out) == 1:
                x, y, z = st.columns(3)
                x.metric("Nitrogen (N)", f'{results["N"]["mean"][0]:.6f}')
                y.metric("Phosphorus (P)", f'{results["P"]["mean"][0]:.6f}')
                z.metric("Potassium (K)", f'{results["K"]["mean"][0]:.6f}')

            st.metric("Total inference time", f"{elapsed_ms:.2f} ms")
            st.caption("Time includes preprocessing and all five fold models for N, P and K.")

            with st.expander("Fold-wise predictions"):
                for target in TARGETS:
                    st.markdown(f"**{target} — fold outputs**")
                    fold_df = pd.DataFrame(
                        results[target]["folds"].T,
                        columns=[f"Fold {i+1}" for i in range(fold_count)]
                    )
                    st.dataframe(fold_df, use_container_width=True)

            st.download_button(
                "Download predictions CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="soil_npk_predictions.csv",
                mime="text/csv",
            )

            st.info(
                "The displayed prediction is the mean of the five fold-specific "
                "models. Fold standard deviation indicates model disagreement; "
                "it is not a calibrated confidence interval. Validate this "
                "inference implementation against held-out samples before "
                "using predictions as soil measurements."
            )
    except Exception as exc:
        st.error(f"Failed to process uploaded CSV or run prediction: {exc}")
else:
    st.info("Upload your spectral CSV to start.")
