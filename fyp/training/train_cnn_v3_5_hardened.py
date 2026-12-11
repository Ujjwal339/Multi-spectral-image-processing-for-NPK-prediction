#!/usr/bin/env python3

import copy
import glob
import os
import random
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, f1_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader

from npk_validation import (
    assert_group_disjoint, validate_wavelength_schema, write_oof_csv,
)

# ----------------------------- Paths/config -----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_CANDIDATES = list(dict.fromkeys([
    SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path.home() / 'Soil_NPK',
    Path.home() / 'Soil_NPK' / 'fyp_env'
]))
MASTER_CSV = next((p / 'lucas_npk_clean.csv' for p in ROOT_CANDIDATES if (p / 'lucas_npk_clean.csv').is_file()), None)
SPECTRA_DIR_CANDIDATES = []
for root in ROOT_CANDIDATES:
    SPECTRA_DIR_CANDIDATES.extend([
        root / 'LUCAS2015_spectra' / 'LUCAS2015_Soil_Spectra_EU28',
        root / 'LUCAS2015_Soil_Spectra_EU28',
        root / 'data' / 'LUCAS2015_spectra' / 'LUCAS2015_Soil_Spectra_EU28',
    ])
SPECTRA_DIR = next((p for p in SPECTRA_DIR_CANDIDATES if p.is_dir()), None)
SPECTRA_FILE_SEARCH_DIRS = [SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path('/mnt/data')]
_raw_spectra_files = sorted({f.resolve() for d in SPECTRA_FILE_SEARCH_DIRS if d.is_dir() for pattern in ('spectra*.csv', 'Spectra*.csv') for f in d.glob(pattern) if f.is_file()})
# Avoid double-loading attachment duplicates such as 'spectra_ AT (1).csv'.
SPECTRA_FILES = []
_seen_spectra_names = set()
for _f in _raw_spectra_files:
    _normalized_name = re.sub(r' \(\d+\)(?=\.csv$)', '', _f.name, flags=re.IGNORECASE)
    _normalized_name = re.sub(r'\s+(?=\.csv$)', '', _normalized_name).lower()
    if _normalized_name not in _seen_spectra_names:
        SPECTRA_FILES.append(_f)
        _seen_spectra_names.add(_normalized_name)
OUT_DIR = MASTER_CSV.parent if MASTER_CSV else SCRIPT_DIR
WEIGHTS_PATH = OUT_DIR / 'best_npk_cnn_v3_4_all_fixes.pt'
PIPELINE_PATH = OUT_DIR / 'FINAL_NPK_CNN_v3_4_ALL_FIXES_PIPELINE.pt'
METRICS_PATH = OUT_DIR / 'npk_cnn_v3_4_all_fixes_metrics.txt'
PREDICTIONS_PATH = OUT_DIR / 'npk_cnn_v3_4_all_fixes_oof_predictions.csv'

SEED = 42
SG_WINDOW = 21
SG_POLY = 2
PLS_COMPONENTS = {'N': 20, 'P': 25, 'K': 25}
P_BOUNDS = [1.4, 12.6, 24.9, 44.4]
P_TARGET_TRANSFORM = os.environ.get('SOIL_NPK_P_TRANSFORM', 'raw').strip().lower()  # raw or log1p
BATCH_SIZE = 64
MAX_EPOCHS = 120
PATIENCE = 25
MIN_DELTA = 0.001
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
N_OUTER_FOLDS = 5
VALIDATION_GROUP_FRACTION = 0.10  # smaller validation-country split leaves more countries for training
# Preserve v3.4's chemistry-assisted default for metric comparability.
# Set SOIL_NPK_INPUT_MODE=spectra_only for a drone-oriented experiment; that
# mode does not require lab chemistry at inference. Chemistry mode does.
INPUT_MODE = os.environ.get('SOIL_NPK_INPUT_MODE', 'chemistry').strip().lower()

BASE_CHEM = ['pH', 'Clay', 'Silt', 'Sand', 'OC']


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def is_wavelength_col(c):
    try: return np.isfinite(float(str(c).strip()))
    except (TypeError, ValueError): return False


def resolve_col(df, candidates):
    lower = {str(c).strip().lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns: return c
        if c.lower() in lower: return lower[c.lower()]
    return None


def make_chem_features(df):
    """Mirror the previous XGBoost chemistry engineering where inputs exist."""
    d = df.copy()
    for c in BASE_CHEM:
        if c not in d.columns:
            d[c] = np.nan
    d['Clay_pH'] = d['Clay'] * d['pH']
    d['CEC_proxy'] = d['Clay'] * 0.5 + d['OC'] * 2.0
    d['Texture_Index'] = (d['Clay'] + d['Silt']) / 2.0
    d['P_Buffer_Index'] = d['Clay'] * d['pH']
    d['OC_Clay_Ratio'] = d['OC'] / (d['Clay'] + 1.0)
    d['Soil_Reactivity'] = d['pH'] * d['OC']
    d['Clay_OC_Product'] = d['Clay'] * d['OC']
    d['Texture_Reactivity'] = d['Clay'] + d['Silt']
    d['K_Exchangeable_Proxy'] = d['Clay'] * d['pH'] * 0.1
    d['K_Weathering_Index'] = d['Sand'] / (d['Clay'] + 1.0)
    cols = BASE_CHEM + [
        'Clay_pH', 'CEC_proxy', 'Texture_Index', 'P_Buffer_Index',
        'OC_Clay_Ratio', 'Soil_Reactivity', 'Clay_OC_Product',
        'Texture_Reactivity', 'K_Exchangeable_Proxy', 'K_Weathering_Index'
    ]
    # Avoid adding all-empty source columns as inputs.
    cols = [c for c in cols if c in d.columns and d[c].notna().any()]
    if not cols:
        raise ValueError('No chemistry features available. Check lucas_npk_clean.csv columns.')
    return d[cols].replace([np.inf, -np.inf], np.nan), cols


def preprocess_spectra(raw):
    """Returns two wavelength-ordered channels: SG-smoothed SNV and SG1."""
    raw = np.asarray(raw, dtype=np.float32)
    mean = np.mean(raw, axis=1, keepdims=True)
    std = np.std(raw, axis=1, keepdims=True)
    std = np.maximum(std, 1e-8)
    snv = (raw - mean) / std
    smooth = savgol_filter(snv, SG_WINDOW, SG_POLY, deriv=0, axis=1).astype(np.float32)
    deriv = savgol_filter(snv, SG_WINDOW, SG_POLY, deriv=1, axis=1).astype(np.float32)
    # XGBoost used [smooth, derivative] stacks. Keep these as two channels for CNN
    # so convolution does not treat the end of one stack as adjacent to the other.
    return np.stack([smooth, deriv], axis=1).astype(np.float32)


class SoilDataset(Dataset):
    def __init__(self, spec, aux, y):
        self.spec = torch.from_numpy(np.asarray(spec, dtype=np.float32))
        self.aux = torch.from_numpy(np.asarray(aux, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.spec[i], self.aux[i], self.y[i]


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=5, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=kernel//2, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=kernel//2, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)
    def forward(self, x): return self.act(x + self.net(x))


class TargetCNN(nn.Module):
    """Independent target-specific CNN with spectral and PLS/chemistry branches."""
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
            nn.Linear(256 + 48, 128), nn.ReLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(128, output_size)
        )
    def forward(self, spec, aux):
        out = self.head(torch.cat([self.spec_net(spec), self.aux_net(aux)], dim=1))
        # K-only bounded head: standardized prediction is restricted to (-3.5, +3.5).
        if self.bounded_output:
            out = torch.tanh(out) * self.output_bound
        return out


def regression_metrics(y_true, y_pred):
    return {'R2': float(r2_score(y_true, y_pred)),
            'MAE': float(mean_absolute_error(y_true, y_pred)),
            'RMSE': float(np.sqrt(np.mean((np.asarray(y_true)-np.asarray(y_pred))**2)))}


def train_one_target(name, spec, aux, y_model, train_idx, val_idx, test_idx, device):
    """Train one regressor. K uses train-only p99 winsorization + bounded standardized output."""
    y_model = np.asarray(y_model, dtype=np.float32)
    y_fit = y_model.copy()
    k_train_p99 = None
    if name == 'K':
        # y_model is log1p(K). Estimate the winsorization threshold from outer-train rows only.
        raw_k = np.expm1(np.maximum(y_model.astype(np.float64), 0.0))
        k_train_p99 = float(np.percentile(raw_k[train_idx], 99))
        raw_k_train_capped = np.minimum(raw_k[train_idx], k_train_p99)
        y_fit[train_idx] = np.log1p(raw_k_train_capped).astype(np.float32)
        print(f'K training-only winsorization: p99={k_train_p99:.3f}; '
              f'capped train rows={int(np.sum(raw_k[train_idx] > k_train_p99))}')

    # Target scaling is fitted only on the actual (possibly K-winsorized) training targets.
    y_mean = float(y_fit[train_idx].mean())
    y_std = max(float(y_fit[train_idx].std()), 1e-8)
    y_scaled_fit = (y_fit - y_mean) / y_std
    # Evaluation targets remain the original uncapped labels; only K training labels are winsorized.
    y_scaled_eval = (y_model - y_mean) / y_std

    train_loader = DataLoader(SoilDataset(spec[train_idx], aux[train_idx], y_scaled_fit[train_idx]),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(SoilDataset(spec[val_idx], aux[val_idx], y_scaled_eval[val_idx]),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=(device.type == 'cuda'))
    test_loader = DataLoader(SoilDataset(spec[test_idx], aux[test_idx], y_scaled_eval[test_idx]),
                             batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                             pin_memory=(device.type == 'cuda'))

    model = TargetCNN(aux.shape[1], 1, bounded_output=(name == 'K'), output_bound=3.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    criterion = nn.HuberLoss(delta=1.0)
    best_loss, best_state, wait, best_epoch = float('inf'), None, 0, 0

    def transformed_to_original(transformed, clip_log=True):
        transformed = np.asarray(transformed, dtype=np.float64)
        if name in {'N', 'K'} or (name == 'P' and P_TARGET_TRANSFORM == 'log1p'):
            if clip_log:
                transformed = np.clip(transformed, 0.0, 80.0)
            return np.expm1(transformed)
        return np.maximum(transformed, 0.0)

    def pred_std_to_original(pred_std, apply_k_clip=True):
        pred_std = np.asarray(pred_std, dtype=np.float64)
        if name == 'K' and apply_k_clip:
            # Safety guard before inverse target scaling + expm1; retain raw predictions separately.
            pred_std = np.clip(pred_std, -4.0, 4.0)
        transformed = pred_std * y_std + y_mean
        return transformed_to_original(transformed, clip_log=True)

    print(f'\n--- Training independent {name} REGRESSOR | aux features={aux.shape[1]} ---')
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); loss_sum = 0.0; nb = 0
        for xs, xa, yt in train_loader:
            xs = xs.to(device, non_blocking=True)
            xa = xa.to(device, non_blocking=True)
            yt = yt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(xs, xa).squeeze(1)
            loss = criterion(out, yt)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); loss_sum += float(loss.item()); nb += 1
        scheduler.step()
        model.eval(); val_sum = 0.0; n_batches = 0; pred_list=[]; true_list=[]
        with torch.no_grad():
            for xs, xa, yt in val_loader:
                xs, xa, yt = xs.to(device), xa.to(device), yt.to(device)
                out = model(xs, xa).squeeze(1)
                loss = criterion(out, yt)
                val_sum += float(loss.item()); n_batches += 1
                pred_list.extend(out.cpu().numpy())
                true_list.extend(yt.cpu().numpy())
        val_loss = val_sum / max(n_batches, 1)
        val_pred_orig = pred_std_to_original(np.asarray(pred_list), apply_k_clip=True)
        val_true_orig = transformed_to_original(y_model[val_idx], clip_log=True)
        score_text = f'{name}_R2={r2_score(val_true_orig, val_pred_orig):.3f} MAE={mean_absolute_error(val_true_orig, val_pred_orig):.3f}'
        print(f'{name} Epoch {epoch:03d}/{MAX_EPOCHS} train={loss_sum/max(nb,1):.4f} val={val_loss:.4f} {score_text} lr={optimizer.param_groups[0]["lr"]:.2e}')
        if np.isfinite(val_loss) and val_loss < best_loss - MIN_DELTA:
            best_loss, wait, best_epoch = val_loss, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f'{name}: early stopping at epoch {epoch}; best epoch={best_epoch}, val_loss={best_loss:.4f}')
                break

    if best_state is None:
        raise RuntimeError(f'{name}: no finite best validation checkpoint')
    model.load_state_dict(best_state); model.to(device); model.eval()
    preds=[]
    with torch.no_grad():
        for xs, xa, _ in test_loader:
            out = model(xs.to(device), xa.to(device)).squeeze(1)
            preds.extend(out.cpu().numpy())
    preds = np.asarray(preds, dtype=np.float64)
    true_transformed = np.asarray(y_model[test_idx], dtype=np.float64)
    true_orig = transformed_to_original(true_transformed, clip_log=True)
    pred_transformed_unscaled = preds * y_std + y_mean
    pred_orig_unclipped = transformed_to_original(pred_transformed_unscaled, clip_log=True)
    pred_orig_safe = pred_std_to_original(preds, apply_k_clip=True)

    metrics = {
        **regression_metrics(true_orig, pred_orig_safe),
        'unclipped_R2': float(r2_score(true_orig, pred_orig_unclipped)),
        'unclipped_MAE': float(mean_absolute_error(true_orig, pred_orig_unclipped)),
        'unclipped_RMSE': float(np.sqrt(np.mean((true_orig - pred_orig_unclipped) ** 2))),
        'target_transform': ('log1p' if name in {'N', 'K'} or (name == 'P' and P_TARGET_TRANSFORM == 'log1p') else 'raw'),
        'true_min': float(np.min(true_orig)), 'true_median': float(np.median(true_orig)),
        'true_p95': float(np.percentile(true_orig, 95)), 'true_p99': float(np.percentile(true_orig, 99)),
        'true_max': float(np.max(true_orig)),
        'pred_min': float(np.min(pred_orig_safe)), 'pred_median': float(np.median(pred_orig_safe)),
        'pred_p95': float(np.percentile(pred_orig_safe, 95)), 'pred_p99': float(np.percentile(pred_orig_safe, 99)),
        'pred_max': float(np.max(pred_orig_safe)),
        'pred_max_unclipped': float(np.max(pred_orig_unclipped)),
        'predicted_target_standardized_min': float(np.min(preds)),
        'predicted_target_standardized_max': float(np.max(preds)),
        'best_epoch': best_epoch, 'best_val_loss': best_loss,
    }
    if name == 'K':
        metrics.update({
            'K_train_p99_winsorization_threshold': float(k_train_p99),
            'K_train_rows_above_p99': int(np.sum(np.expm1(np.maximum(y_model[train_idx], 0.0)) > k_train_p99)),
            'K_test_predictions_clipped_at_pm4': int(np.sum((preds < -4.0) | (preds > 4.0))),
            'K_bounded_output': True,
            'K_output_bound_standardized': 3.5,
        })
    pred_details = {
        'true_value': true_orig.astype(np.float64),
        'predicted_value': pred_orig_safe.astype(np.float64),
        'predicted_value_unclipped': pred_orig_unclipped.astype(np.float64),
        'true_target_transformed': true_transformed,
        'predicted_target_transformed_unscaled': pred_transformed_unscaled,
        'predicted_target_standardized': preds,
    }
    if name in {'N', 'K'}:
        pred_details['true_log1p'] = true_transformed
        pred_details['predicted_log1p_unclipped'] = pred_transformed_unscaled
        metrics.update({
            'log1p_R2_unclipped': float(r2_score(true_transformed, pred_transformed_unscaled)),
            'log1p_MAE_unclipped': float(mean_absolute_error(true_transformed, pred_transformed_unscaled)),
            'log1p_RMSE_unclipped': float(np.sqrt(np.mean((true_transformed - pred_transformed_unscaled) ** 2))),
        })
    if name == 'P' and P_TARGET_TRANSFORM == 'log1p':
        pred_details['true_log1p'] = np.log1p(true_orig)
        pred_details['predicted_log1p_unclipped'] = pred_transformed_unscaled
    if name == 'K':
        spec_test = np.asarray(spec[test_idx], dtype=np.float64)
        aux_test = np.asarray(aux[test_idx], dtype=np.float64)
        pred_details.update({
            'k_pls_max_abs_z': np.max(np.abs(aux_test), axis=1),
            'k_pls_l2_norm': np.linalg.norm(aux_test, axis=1),
            'spectra_max_abs_z': np.max(np.abs(spec_test), axis=(1, 2)),
            'spectra_rms_z': np.sqrt(np.mean(spec_test ** 2, axis=(1, 2))),
            'spectra_nonfinite_count': np.sum(~np.isfinite(spec_test), axis=(1, 2)).astype(np.int64),
        })
    artifact = {
        'state_dict': best_state, 'target': name, 'aux_size': int(aux.shape[1]),
        'is_classification': False, 'target_transform': metrics['target_transform'],
        'target_mean': y_mean, 'target_std': y_std,
        'p_transform': P_TARGET_TRANSFORM if name == 'P' else None,
        'k_train_p99_winsorization_threshold': k_train_p99 if name == 'K' else None,
        'k_output_bounded': bool(name == 'K'), 'k_output_bound_standardized': 3.5 if name == 'K' else None,
        'k_inverse_transform_clip_standardized': [-4.0, 4.0] if name == 'K' else None,
        'best_epoch': best_epoch, 'best_val_loss': best_loss,
    }
    return artifact, metrics, pred_details

def load_spectra_table():
    """Load spectra from the LUCAS folder or the single merged spectra CSV."""
    if SPECTRA_DIR is not None:
        files = sorted(glob.glob(str(SPECTRA_DIR / '*.csv')))
    else:
        files = [str(p) for p in SPECTRA_FILES]
    if not files:
        raise FileNotFoundError(
            'Could not locate spectral CSVs. Put the complete country spectral files '
            'in LUCAS2015_Soil_Spectra_EU28 or beside this script.'
        )
    frames = []
    ref_bands = None
    for path in files:
        df = pd.read_csv(path, low_memory=False)
        idc = resolve_col(df, ['PointID', 'pointid', 'POINTID'])
        if idc is None:
            continue
        if idc != 'PointID':
            df = df.rename(columns={idc: 'PointID'})
        # Sort by physical wavelength, then fail closed on missing endpoints,
        # duplicated bands, wrong range, or a country file with a different schema.
        bands = sorted([c for c in df.columns if is_wavelength_col(c)], key=lambda c: float(str(c).strip()))
        if not bands:
            continue
        validate_wavelength_schema(bands, reference_columns=ref_bands if ref_bands is not None else None)
        if ref_bands is None:
            ref_bands = bands
        keep_bands = list(ref_bands)
        keep = ['PointID'] + keep_bands
        geo = resolve_col(df, ['NUTS_0', 'NUTS0', 'COUNTRY', 'country'])
        if geo is not None and geo not in keep:
            keep.append(geo)
        selected = df[keep].copy()
        if geo is not None and geo != 'NUTS_0':
            selected = selected.rename(columns={geo: 'NUTS_0'})
        frames.append(selected)
    if not frames:
        raise ValueError('No valid spectral CSV with PointID and numeric wavelength columns found.')
    spectra = pd.concat(frames, ignore_index=True)
    spectra['PointID'] = spectra['PointID'].astype(str).str.strip()
    band_cols = [c for c in ref_bands if c in spectra.columns]
    agg = {b: 'mean' for b in band_cols}
    if 'NUTS_0' in spectra.columns:
        agg['NUTS_0'] = 'first'
    spectra = spectra.groupby('PointID', as_index=False, sort=False).agg(agg)
    return spectra, band_cols


def prepare_fold_features(merged, band_cols, train_idx, val_idx, test_idx, input_mode):
    """Fit all imputers/scalers/PLS on this fold's training rows only."""
    raw = merged[band_cols].to_numpy(dtype=np.float32, copy=True)
    raw[~np.isfinite(raw)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        band_medians = np.nanmedian(raw[train_idx], axis=0)
    if not np.isfinite(band_medians).all():
        bad = [str(band_cols[i]) for i in np.where(~np.isfinite(band_medians))[0][:10]]
        raise ValueError(f'Spectral bands entirely missing in fold training data: {bad}')
    rr, cc = np.where(~np.isfinite(raw))
    raw[rr, cc] = band_medians[cc]
    spec_channels = preprocess_spectra(raw)
    del raw

    n_bands = len(band_cols)
    # Fit a scaler for each channel on training rows only. This is equivalent to
    # scaling the two concatenated feature blocks, but avoids a huge 8400-column copy.
    spec_scalers = []
    spec_scaled = np.empty_like(spec_channels, dtype=np.float32)
    for channel in range(2):
        scaler = StandardScaler()
        scaler.fit(spec_channels[train_idx, channel, :])
        spec_scaled[:, channel, :] = scaler.transform(spec_channels[:, channel, :]).astype(np.float32)
        spec_scalers.append(scaler)
    del spec_channels
    pls_matrix = np.concatenate([spec_scaled[:, 0, :], spec_scaled[:, 1, :]], axis=1)

    chem_cols, chem_imputer, chem_scaler = [], None, None
    chem_scaled = None
    if input_mode == 'chemistry':
        chem_df, chem_cols = make_chem_features(merged)
        chem_imputer = SimpleImputer(strategy='median')
        chem_scaler = StandardScaler()
        chem_train_imp = chem_imputer.fit_transform(chem_df.iloc[train_idx]).astype(np.float32)
        chem_scaled = np.empty((len(merged), len(chem_cols)), dtype=np.float32)
        chem_scaled[train_idx] = chem_scaler.fit_transform(chem_train_imp).astype(np.float32)
        other_idx = np.concatenate([val_idx, test_idx])
        chem_other = chem_imputer.transform(chem_df.iloc[other_idx]).astype(np.float32)
        chem_scaled[other_idx] = chem_scaler.transform(chem_other).astype(np.float32)

    yN_raw = merged['N'].to_numpy(np.float32)
    yK_raw = merged['K'].to_numpy(np.float32)
    yP_raw = merged['P'].to_numpy(np.float32)
    yN_log = np.log1p(yN_raw).astype(np.float32)
    yK_log = np.log1p(yK_raw).astype(np.float32)
    # The K PLS target is also winsorized using the outer-training fold only.
    # Held-out target values are left unchanged for evaluation.
    k_pls_train_p99 = float(np.percentile(yK_raw[train_idx], 99))
    yK_log_for_pls = yK_log.copy()
    yK_log_for_pls[train_idx] = np.log1p(np.minimum(yK_raw[train_idx], k_pls_train_p99)).astype(np.float32)
    if P_TARGET_TRANSFORM not in {'raw', 'log1p'}:
        raise ValueError('SOIL_NPK_P_TRANSFORM must be raw or log1p.')
    yP = (np.log1p(yP_raw) if P_TARGET_TRANSFORM == 'log1p' else yP_raw).astype(np.float32)
    # Standardize PLS targets using only the fold training samples.
    p_pls_mean = float(yP[train_idx].mean())
    p_pls_std = max(float(yP[train_idx].std()), 1e-8)
    p_pls_target = (yP - p_pls_mean) / p_pls_std
    targets_for_pls = {'N': yN_log, 'P': p_pls_target.astype(np.float32), 'K': yK_log_for_pls}
    aux_by_target, pls_models, pls_scalers = {}, {}, {}
    for name, target in targets_for_pls.items():
        n_comp = PLS_COMPONENTS[name]
        if n_comp >= len(train_idx):
            raise ValueError(f'PLS components {n_comp} must be below fold training sample count.')
        pls = PLSRegression(n_components=n_comp, scale=False, max_iter=500)
        pls.fit(pls_matrix[train_idx], target[train_idx])
        scores = np.asarray(pls.transform(pls_matrix), dtype=np.float32)
        psc = StandardScaler().fit(scores[train_idx])
        scores = psc.transform(scores).astype(np.float32)
        # Keep N's proven spectra/PLS input unchanged. Add chemistry features to P and K only.
        if input_mode == 'chemistry' and name in {'P', 'K'}:
            aux_by_target[name] = np.concatenate([chem_scaled, scores], axis=1).astype(np.float32)
        else:
            aux_by_target[name] = scores
        pls_models[name] = pls
        pls_scalers[name] = psc
    artifacts = {
        'band_medians': band_medians.astype(np.float32),
        'spectral_scalers': spec_scalers,
        'pls_models': pls_models,
        'pls_scalers': pls_scalers,
        'chem_columns': chem_cols,
        'chem_imputer': chem_imputer,
        'chem_scaler': chem_scaler,
        'k_pls_train_p99_winsorization_threshold': k_pls_train_p99,
    }
    return spec_scaled, aux_by_target, {'N': yN_log, 'P': yP, 'K': yK_log}, artifacts


def main():
    seed_everything()
    if INPUT_MODE not in {'spectra_only', 'chemistry'}:
        raise ValueError('SOIL_NPK_INPUT_MODE must be spectra_only or chemistry.')
    if MASTER_CSV is None:
        raise FileNotFoundError('Could not locate lucas_npk_clean.csv; place it beside this script or in the project directory.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 76)
    print('SOIL NPK CNN v3.4 — P/K CHEMISTRY + K WINSORIZATION/BOUNDED OUTPUT/CLIPPING')
    print(f'Device: {device}; input mode: {INPUT_MODE}; P transform: {P_TARGET_TRANSFORM}; outer folds: {N_OUTER_FOLDS}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    master = pd.read_csv(MASTER_CSV, low_memory=False)
    id_col = resolve_col(master, ['PointID', 'pointid', 'POINTID'])
    n_col = resolve_col(master, ['N', 'N_total', 'nitrogen'])
    p_col = resolve_col(master, ['P', 'P_total', 'phosphorus'])
    k_col = resolve_col(master, ['K', 'K_total', 'potassium'])
    if not all([id_col, n_col, p_col, k_col]):
        raise ValueError(f'Missing required columns: ID={id_col}, N={n_col}, P={p_col}, K={k_col}')
    rename = {id_col: 'PointID', n_col: 'N', p_col: 'P', k_col: 'K'}
    master = master.rename(columns=rename)
    master['PointID'] = master['PointID'].astype(str).str.strip()
    spectra, band_cols = load_spectra_table()
    merged = spectra.merge(master, on='PointID', how='inner', suffixes=('', '_master'))
    if 'NUTS_0_master' in merged.columns:
        if 'NUTS_0' in merged.columns:
            merged['NUTS_0'] = merged['NUTS_0'].fillna(merged['NUTS_0_master'])
        else:
            merged['NUTS_0'] = merged['NUTS_0_master']
        merged = merged.drop(columns=['NUTS_0_master'])
    merged = merged.dropna(subset=['N', 'P', 'K'])
    merged = merged[(merged['N'] > 0) & (merged['P'] >= 0) & (merged['K'] > 0)].reset_index(drop=True)
    print(f'Merged rows: {len(merged):,}; spectral bands: {len(band_cols):,}')
    print(f'Spectral source files detected: {len(SPECTRA_FILES) if SPECTRA_DIR is None else len(glob.glob(str(SPECTRA_DIR / "*.csv")))}')
    if 'NUTS_0' not in merged.columns or merged['NUTS_0'].isna().all():
        raise ValueError('Country column NUTS_0 is unavailable; country-grouped evaluation requires it.')
    groups = merged['NUTS_0'].fillna('UNKNOWN').astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < N_OUTER_FOLDS:
        raise ValueError(f'Need at least {N_OUTER_FOLDS} countries/groups; found {len(unique_groups)}.')

    # Outer GroupKFold: each country's rows are held out for test exactly once.
    outer_cv = GroupKFold(n_splits=N_OUTER_FOLDS)
    all_fold_metrics = {n: [] for n in ['N', 'P', 'K']}
    oof_prediction_frames = []
    fold_artifacts = []
    for fold, (trainval_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(merged)), groups=groups), start=1):
        # GroupShuffleSplit carves validation countries only from outer training countries.
        inner = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_GROUP_FRACTION, random_state=SEED + fold)
        rel_train, rel_val = next(inner.split(np.zeros(len(trainval_idx)), groups=groups[trainval_idx]))
        train_idx = trainval_idx[rel_train]
        val_idx = trainval_idx[rel_val]
        # Keep the group key attached to every partition and assert disjointness.
        train_countries = np.unique(groups[train_idx])
        val_countries = np.unique(groups[val_idx])
        test_countries = np.unique(groups[test_idx])
        assert_group_disjoint(groups, train_idx, val_idx, test_idx, fold=fold)
        print(f'\n========== OUTER FOLD {fold}/{N_OUTER_FOLDS} ==========')
        print(f'Samples train/val/test: {len(train_idx):,}/{len(val_idx):,}/{len(test_idx):,}')
        print(f'Countries train/val/test: {len(train_countries)}/{len(val_countries)}/{len(test_countries)}')
        spec_scaled, aux_by_target, targets, prep_artifacts = prepare_fold_features(
            merged, band_cols, train_idx, val_idx, test_idx, INPUT_MODE
        )
        target_artifacts = {}
        fold_metrics = {}
        for name in ['N', 'P', 'K']:
            art, met, pred_details = train_one_target(name, spec_scaled, aux_by_target[name], targets[name],
                                                      train_idx, val_idx, test_idx, device)
            target_artifacts[name] = art
            fold_metrics[name] = met
            all_fold_metrics[name].append(met)
            pred_frame = pd.DataFrame({
                'fold': fold, 'PointID': merged.iloc[test_idx]['PointID'].astype(str).to_numpy(),
                'country': groups[test_idx], 'target': name,
                'true_value': pred_details['true_value'],
                'predicted_value': pred_details['predicted_value'],
            })
            for detail_name, detail_value in pred_details.items():
                if detail_name not in {'true_value', 'predicted_value'} and np.ndim(detail_value) > 0:
                    pred_frame[detail_name] = detail_value
            oof_prediction_frames.append(pred_frame)
            if name == 'K':
                train_k = merged.iloc[train_idx]['K'].to_numpy(dtype=float)
                met['train_K_max'] = float(np.max(train_k))
                met['test_K_max'] = float(np.max(merged.iloc[test_idx]['K'].to_numpy(dtype=float)))
                met['count_pred_above_train_K_max'] = int(np.sum(pred_details['predicted_value'] > np.max(train_k)))
                met['count_true_above_train_K_max'] = int(np.sum(merged.iloc[test_idx]['K'].to_numpy(dtype=float) > np.max(train_k)))
                print(f"K diagnostic fold {fold}: train max={met['train_K_max']:.3f}; test max={met['test_K_max']:.3f}; predicted max={met['pred_max']:.3f}; predictions above train max={met['count_pred_above_train_K_max']}")
                for diag_col in ['k_pls_max_abs_z', 'k_pls_l2_norm', 'spectra_max_abs_z', 'spectra_rms_z', 'predicted_target_standardized']:
                    vals = np.asarray(pred_details[diag_col], dtype=float)
                    print(f"  K diagnostic {diag_col}: min={np.nanmin(vals):.3f}, p50={np.nanpercentile(vals, 50):.3f}, p95={np.nanpercentile(vals, 95):.3f}, p99={np.nanpercentile(vals, 99):.3f}, max={np.nanmax(vals):.3f}")
            print(f'FOLD {fold} HELD-OUT {name}: {met}')
        fold_artifacts.append({
            'fold': fold,
            'models': target_artifacts,
            'preprocessing': prep_artifacts,
            'test_countries': test_countries.tolist(),
            'train_countries': train_countries.tolist(),
            'validation_countries': val_countries.tolist(),
            'metrics': fold_metrics,
        })
        del spec_scaled, aux_by_target
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # Summarize mean and standard deviation across the five held-out country folds.
    summary = {}
    for name, fold_results in all_fold_metrics.items():
        summary[name] = {}
        keys = ['R2', 'MAE', 'RMSE']
        for key in keys:
            values = np.asarray([m[key] for m in fold_results], dtype=float)
            summary[name][key] = {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1))}

    # Pool out-of-fold predictions: each row is predicted only by a model that did
    # not train on that row's country. These metrics complement fold-average metrics.
    oof_df = pd.concat(oof_prediction_frames, ignore_index=True) if oof_prediction_frames else pd.DataFrame()
    if not oof_df.empty:
        write_oof_csv(oof_df, PREDICTIONS_PATH)
    pooled_summary = {}
    for name in ['N', 'P', 'K']:
        subset = oof_df[oof_df['target'] == name]
        if subset.empty:
            continue
        pooled_summary[name] = regression_metrics(subset['true_value'], subset['predicted_value'])
        # The concatenated OOF table has the union of columns from N/P/K.
        # For raw-P regression, the log1p columns exist but are NaN for P rows.
        # Calculate log metrics only for targets that actually use log1p, and
        # guard against any non-finite pairs in the diagnostic columns.
        should_report_log_metrics = (name in {'N', 'K'} or
                                     (name == 'P' and P_TARGET_TRANSFORM == 'log1p'))
        if should_report_log_metrics and 'true_log1p' in subset.columns and 'predicted_log1p_unclipped' in subset.columns:
            log_true = pd.to_numeric(subset['true_log1p'], errors='coerce').to_numpy(dtype=float)
            log_pred = pd.to_numeric(subset['predicted_log1p_unclipped'], errors='coerce').to_numpy(dtype=float)
            valid_log = np.isfinite(log_true) & np.isfinite(log_pred)
            invalid_log_count = int((~valid_log).sum())
            if valid_log.sum() > 0:
                pooled_summary[name].update({
                    'log1p_R2_unclipped': float(r2_score(log_true[valid_log], log_pred[valid_log])) if valid_log.sum() >= 2 else float('nan'),
                    'log1p_MAE_unclipped': float(mean_absolute_error(log_true[valid_log], log_pred[valid_log])),
                    'log1p_RMSE_unclipped': float(np.sqrt(np.mean((log_true[valid_log] - log_pred[valid_log]) ** 2))),
                    'log1p_valid_rows': int(valid_log.sum()),
                    'log1p_invalid_rows_excluded': invalid_log_count,
                })
            else:
                pooled_summary[name].update({
                    'log1p_R2_unclipped': float('nan'),
                    'log1p_MAE_unclipped': float('nan'),
                    'log1p_RMSE_unclipped': float('nan'),
                    'log1p_valid_rows': 0,
                    'log1p_invalid_rows_excluded': invalid_log_count,
                })

    pipeline = {
        'version': 'cnn-v3.5-hardened-spectral-schema-group-cv-oof-validation',
        'input_mode': INPUT_MODE,
        'models_by_fold': fold_artifacts,
        'band_cols': [str(c) for c in band_cols],
        'spectral_preprocessing': {
            'snv': True, 'savgol_window': SG_WINDOW, 'savgol_polyorder': SG_POLY,
            'channels': ['savgol_smoothed_snv', 'savgol_first_derivative_snv'],
            'channel_scaling': 'separate per-channel StandardScaler fitted on training rows only',
        },
        'pls_components': PLS_COMPONENTS,
        'p_task': 'regression',
        'k_training_fixes': {'train_only_p99_winsorization': True, 'bounded_standardized_output': 3.5, 'inverse_transform_clip_standardized': [-4.0, 4.0]},
        'target_specific_chemistry': {'N': False, 'P': INPUT_MODE == 'chemistry', 'K': INPUT_MODE == 'chemistry'},
        'validation_group_fraction': VALIDATION_GROUP_FRACTION,
        'p_target_transform': P_TARGET_TRANSFORM,
        'cv': '5-fold GroupKFold by country; validation countries split only from each outer training fold; disjointness asserted',
        'spectral_schema_validation': {'expected_bands': 4200, 'expected_min_nm': 400.0, 'expected_max_nm': 2499.5, 'per_file_wavelength_match': True},
        'oof_csv_validation': 'comma-delimited, index-free, read-back schema/row-count checked before replacement',
        'metrics_by_fold': all_fold_metrics,
        'summary_mean_std': summary,
        'pooled_out_of_fold_summary': pooled_summary,
        'oof_predictions_csv': str(PREDICTIONS_PATH),
        'inference_note': ('Spectra-only model: chemistry features are not required.' if INPUT_MODE == 'spectra_only'
                           else 'N uses spectra/PLS only; P and K use spectra/PLS plus chemistry features, which are required at inference for P and K.'),
    }
    torch.save(pipeline, PIPELINE_PATH)
    torch.save({f'fold_{i+1}': {name: artifact['models'][name]['state_dict'] for name in ['N', 'P', 'K']}
                for i, artifact in enumerate(fold_artifacts)}, WEIGHTS_PATH)
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        f.write('SOIL NPK CNN v3.5 — HARDENED SPECTRAL SCHEMA + GROUP CV + OOF CSV VALIDATION\n')
        f.write(f'Device: {device}\nRows: {len(merged)}\nBands: {len(band_cols)}\nInput mode: {INPUT_MODE}\nP transform: {P_TARGET_TRANSFORM}\n')
        f.write('CV: 5-fold GroupKFold by country; fold-specific train-only preprocessing and PLS; train/validation/test country disjointness asserted.\n')
        f.write('Spectral input files are checked for 4200 ordered bands spanning approximately 400–2499.5 nm and must match the reference wavelength schema; partial band coverage fails fast. OOF CSV is comma-delimited/index-free and checked by reading it back before replacement.\n')
        f.write('P is continuous regression with Huber loss and chemistry features (when chemistry mode is enabled). N remains spectra/PLS-only. K uses train-fold-only p99 target winsorization, a tanh-bounded standardized output (±3.5), and ±4 standardized prediction clipping before inverse transform. Test targets are never winsorized. Validation country fraction reduced to 10% to leave more training countries.\n\n')
        for name in ['N', 'P', 'K']:
            f.write(f'{name} fold metrics:\n')
            for i, met in enumerate(all_fold_metrics[name], start=1):
                f.write(f'  Fold {i}: {met}\n')
            f.write(f'{name} mean/std: {summary[name]}\n\n')
        f.write(f'Pooled out-of-fold metrics: {pooled_summary}\n')
        f.write(f'OOF predictions CSV: {PREDICTIONS_PATH}\n')
    print('\n========== CROSS-VALIDATION SUMMARY (mean ± std) ==========')
    for name in ['N', 'P', 'K']:
        print(f'{name}: {summary[name]}')
    print(f'Pooled out-of-fold metrics: {pooled_summary}')
    print('\nSaved:')
    print(f'  Fold models + preprocessing pipeline: {PIPELINE_PATH}')
    print(f'  Metrics: {METRICS_PATH}')
    print(f'  Out-of-fold predictions: {PREDICTIONS_PATH}')
    print('\nNOTE: P/K require chemistry columns at inference in chemistry mode; this may not suit a drone-only deployment.')

if __name__ == '__main__':
    main()
