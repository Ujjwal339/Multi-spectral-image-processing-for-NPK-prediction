
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import product

FILE = Path("ossl_all_L1_v1.2.csv")
CHUNK_SIZE = 2000

N = "n.tot_usda.a623_w.pct"

P_OPTIONS = [
    "p.ext_usda.a1070_mg.kg",  # Mehlich-3
    "p.ext_usda.a270_mg.kg",   # Bray-1
    "p.ext_usda.a274_mg.kg",   # Olsen
]

K_OPTIONS = [
    "k.ext_usda.a1065_mg.kg",  # Mehlich-3
    "k.ext_usda.a725_cmolc.kg",# Exchangeable K
]

header = pd.read_csv(FILE, nrows=0).columns.tolist()
visnir = [
    c for c in header
    if c.startswith("scan_visnir.") and c.endswith("_ref")
]

targets = [c for c in [N] + P_OPTIONS + K_OPTIONS if c in header]

if not visnir:
    raise ValueError("No Vis-NIR spectral columns found.")
if N not in header:
    raise ValueError(f"Missing required nitrogen column: {N}")

p_options = [c for c in P_OPTIONS if c in header]
k_options = [c for c in K_OPTIONS if c in header]

# Keep counts for each target combination.
combos = list(product(p_options, k_options))
counts = {combo: 0 for combo in combos}
counts_complete_spectra = {combo: 0 for combo in combos}
counts_by_target = {c: 0 for c in targets}

rows_scanned = 0
spectra_95_count = 0

usecols = targets + visnir

for chunk in pd.read_csv(
    FILE,
    usecols=usecols,
    chunksize=CHUNK_SIZE,
    low_memory=False
):
    rows_scanned += len(chunk)

    spectra = chunk[visnir].apply(pd.to_numeric, errors="coerce")
    band_count = spectra.notna().sum(axis=1)
    spectrum_95 = band_count >= int(np.ceil(0.95 * len(visnir)))
    spectrum_complete = band_count == len(visnir)
    spectra_95_count += int(spectrum_95.sum())

    values = {
        col: pd.to_numeric(chunk[col], errors="coerce")
        for col in targets
    }

    for col in targets:
        counts_by_target[col] += int(
            (values[col].notna() & spectrum_95).sum()
        )

    n_valid = values[N].notna()

    for p_col, k_col in combos:
        all_targets = (
            n_valid
            & values[p_col].notna()
            & values[k_col].notna()
        )

        counts[(p_col, k_col)] += int(all_targets.sum())
        counts_complete_spectra[(p_col, k_col)] += int(
            (all_targets & spectrum_complete).sum()
        )

print("\n========== OSSL TARGET OVERLAP ==========")
print(f"Rows scanned: {rows_scanned:,}")
print(f"Samples with >=95% Vis-NIR bands: {spectra_95_count:,}")

print("\nEach target with >=95% Vis-NIR bands:")
for col, count in counts_by_target.items():
    print(f"{col}: {count:,}")

print("\nN + P + K overlap:")
for (p_col, k_col), count in counts.items():
    print(f"\nN: {N}")
    print(f"P: {p_col}")
    print(f"K: {k_col}")
    print(f"All 3 labels, any spectral completeness: {count:,}")
    print(
        "All 3 labels + >=95% Vis-NIR: "
        f"{counts_complete_spectra[(p_col, k_col)]:,}"
    )

print("\nAudit finished. No model was trained.")
