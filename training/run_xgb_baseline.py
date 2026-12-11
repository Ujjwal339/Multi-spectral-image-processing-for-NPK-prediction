import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import xgboost as xgb
from scipy.signal import savgol_filter
import glob
from pathlib import Path

SEED = 42
ROOT = Path.home() / "Soil_NPK"
MASTER_CSV  = ROOT / "fyp_env" / "lucas_npk_clean.csv"
SPECTRA_DIR = ROOT / "LUCAS2015_spectra" / "LUCAS2015_Soil_Spectra_EU28"
SG_WINDOW, SG_POLY = 21, 2
PLS_N, PLS_P, PLS_K = 20, 25, 25

def is_wl(c):
    try: return np.isfinite(float(str(c).strip()))
    except: return False

def snv(X):
    m = X.mean(1, keepdims=True)
    s = np.maximum(X.std(1, keepdims=True), 1e-8)
    return (X - m) / s

print("Loading data...")
master = pd.read_csv(MASTER_CSV)
master.columns = [c.strip() for c in master.columns]
# Flexible column resolution
def resolve(df, candidates):
    lmap = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns: return c
        if c.lower() in lmap: return lmap[c.lower()]
    return None

id_col = resolve(master, ['PointID','pointid','POINTID'])
n_col  = resolve(master, ['N','N_total','nitrogen'])
p_col  = resolve(master, ['P','P_total','phosphorus'])
k_col  = resolve(master, ['K','K_total','potassium'])
master = master.rename(columns={id_col:'PointID', n_col:'N', p_col:'P', k_col:'K'})
master['PointID'] = master['PointID'].astype(str).str.strip()

files = sorted(glob.glob(str(SPECTRA_DIR / "*.csv")))
frames = []; ref_bands = None
for f in files:
    df = pd.read_csv(f, low_memory=False)
    id_cols = [c for c in df.columns if str(c).strip().lower() == 'pointid']
    if not id_cols: continue
    df = df.rename(columns={id_cols[0]: 'PointID'})
    df['PointID'] = df['PointID'].astype(str).str.strip()
    bands = [c for c in df.columns if is_wl(c)]
    if not bands: continue
    ref_bands = ref_bands or bands
    keep = ['PointID'] + bands
    if 'NUTS_0' in df.columns: keep.append('NUTS_0')
    frames.append(df[[c for c in keep if c in df.columns]])

spectra = pd.concat(frames, ignore_index=True)
band_cols = [b for b in ref_bands if b in spectra.columns]
agg = {b: 'mean' for b in band_cols}
if 'NUTS_0' in spectra.columns: agg['NUTS_0'] = 'first'
spectra = spectra.groupby('PointID', as_index=False).agg(agg)

merged = spectra.merge(master[['PointID','N','P','K',
    *[c for c in ['pH','Clay','Silt','Sand','OC'] if c in master.columns]]],
    on='PointID', how='inner')
merged = merged.dropna(subset=['N','P','K'])
merged = merged[(merged['N']>0)&(merged['P']>=0)&(merged['K']>0)].reset_index(drop=True)
print(f"Merged: {len(merged):,} rows")

groups = merged['NUTS_0'].fillna('UNKNOWN').astype(str).to_numpy()
X_raw  = merged[band_cols].to_numpy(dtype=np.float32)

# Chemistry features (same as v3.5)
chem_available = [c for c in ['pH','Clay','Silt','Sand','OC'] if c in merged.columns]
if chem_available:
    cdf = merged[chem_available].copy()
    if 'Clay' in cdf and 'pH' in cdf:
        cdf['K_Exch']    = cdf['Clay'] * cdf['pH'] * 0.1
        cdf['K_Weather'] = merged.get('Sand', 0) / (cdf['Clay'] + 1)
        if 'OC' in cdf:
            cdf['OC_Clay'] = cdf['OC'] / (cdf['Clay'] + 1)
    chem_cols = list(cdf.columns)
else:
    cdf = pd.DataFrame(index=merged.index)
    chem_cols = []

yN = merged['N'].to_numpy(np.float32)
yP = merged['P'].to_numpy(np.float32)
yK = merged['K'].to_numpy(np.float32)

outer_cv = GroupKFold(n_splits=5)
n_scores, p_scores, k_scores = [], [], []
klog_scores = []

print("\nRunning XGBoost with SAME country folds as v3.5...")
for fold, (trainval_idx, test_idx) in enumerate(
        outer_cv.split(np.zeros(len(merged)), groups=groups), start=1):

    inner = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED+fold)
    rel_tr, rel_val = next(inner.split(np.zeros(len(trainval_idx)),
                                        groups=groups[trainval_idx]))
    train_idx = trainval_idx[rel_tr]

    # Spectral preprocessing (same as v3.5)
    X_snv  = snv(X_raw)
    X_sg1  = savgol_filter(X_snv, SG_WINDOW, SG_POLY, deriv=1, axis=1)
    X_spec = np.hstack([X_snv, X_sg1]).astype(np.float32)

    # Fill missing with training medians
    med = np.nanmedian(X_spec[train_idx], axis=0)
    rows, cols = np.where(~np.isfinite(X_spec))
    X_spec[rows, cols] = med[cols]

    # Chemistry (same logic as v3.5)
    if chem_cols:
        imputer = SimpleImputer(strategy='median')
        scaler  = StandardScaler()
        c_tr = scaler.fit_transform(imputer.fit_transform(cdf.iloc[train_idx]))
        c_all = np.empty((len(merged), len(chem_cols)), np.float32)
        c_all[train_idx] = c_tr
        c_all[test_idx]  = scaler.transform(imputer.transform(cdf.iloc[test_idx]))
    else:
        c_all = np.zeros((len(merged), 0), np.float32)

    results = {}
    for name, y_raw in [('N', yN), ('P', yP), ('K', yK)]:
        # PLS compression (per-target, per-fold — same as v3.5)
        n_comp = {'N':PLS_N,'P':PLS_P,'K':PLS_K}[name]
        y_tr   = np.log1p(y_raw[train_idx]) if name in ('N','K') else y_raw[train_idx]
        pls    = PLSRegression(n_components=n_comp, scale=False, max_iter=500)
        pls.fit(X_spec[train_idx], y_tr)
        pls_scores_all = pls.transform(X_spec)
        sc  = StandardScaler().fit(pls_scores_all[train_idx])
        pls_sc = sc.transform(pls_scores_all).astype(np.float32)

        # For P and K, append chemistry (same as v3.5)
        if name in ('P','K') and c_all.shape[1] > 0:
            X_tr = np.hstack([pls_sc[train_idx], c_all[train_idx]])
            X_te = np.hstack([pls_sc[test_idx],  c_all[test_idx]])
        else:
            X_tr = pls_sc[train_idx]
            X_te = pls_sc[test_idx]

        y_tr_model = (np.log1p(y_raw[train_idx]) if name in ('N','K')
                      else y_raw[train_idx])
        y_te_true  = y_raw[test_idx]

        model = xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.05,
            max_depth=6, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED,
            verbosity=0, n_jobs=-1
        )
        model.fit(X_tr, y_tr_model,
                  eval_set=[(X_te,
                              np.log1p(y_te_true) if name in ('N','K')
                              else y_te_true)],
                  verbose=False)

        pred = model.predict(X_te)
        if name in ('N','K'):
            pred = np.expm1(np.clip(pred, 0, 80))

        r2  = r2_score(y_te_true, pred)
        mae = mean_absolute_error(y_te_true, pred)
        results[name] = {'R2': r2, 'MAE': mae}

        if name == 'K':
            log_r2 = r2_score(np.log1p(y_te_true), np.log1p(np.maximum(pred,0)))
            klog_scores.append(log_r2)

    n_scores.append(results['N']['R2'])
    p_scores.append(results['P']['R2'])
    k_scores.append(results['K']['R2'])
    print(f"Fold {fold}: N={results['N']['R2']:.3f}  "
          f"P={results['P']['R2']:.3f}  K={results['K']['R2']:.3f}")

print("\n" + "="*60)
print("XGBoost SAME-FOLD RESULTS (fair comparison with v3.5)")
print("="*60)
print(f"  N R²: {np.mean(n_scores):.3f} ± {np.std(n_scores):.3f}")
print(f"  P R²: {np.mean(p_scores):.3f} ± {np.std(p_scores):.3f}")
print(f"  K R²: {np.mean(k_scores):.3f} ± {np.std(k_scores):.3f}")
print(f"  K log1p R²: {np.mean(klog_scores):.3f} ± {np.std(klog_scores):.3f}")
print("="*60)

print("\n--- HEAD-TO-HEAD vs CNN v3.5 ---")
cnn = {'N':0.840, 'P':0.336, 'K':0.336, 'K_log':0.546}
xgb_r = {'N':np.mean(n_scores),'P':np.mean(p_scores),
          'K':np.mean(k_scores),'K_log':np.mean(klog_scores)}
print(f"{'Metric':<12} {'XGBoost':>10} {'CNN v3.5':>10} {'Winner':>10}")
print("-"*44)
for k,label in [('N','N R²'),('P','P R²'),('K','K R²'),('K_log','K log1p R²')]:
    winner = "CNN ✓" if cnn[k] > xgb_r[k] else "XGB ✓"
    print(f"{label:<12} {xgb_r[k]:>10.3f} {cnn[k]:>10.3f} {winner:>10}")
