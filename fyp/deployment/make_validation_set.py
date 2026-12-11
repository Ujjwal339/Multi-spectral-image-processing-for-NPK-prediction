
#!/usr/bin/env python3

"""
30-Sample Soil NPK Validation Dataset Generator

Input files:
  1. lucas_npk_clean.csv
     Contains PointID, N, P, K, pH, Clay, Silt, Sand, OC

  2. Spectral CSV
     Contains PointID and 4200 wavelength columns

Output files:
  1. npk_validation_30_inputs.csv
     4200 spectral columns + 5 chemistry columns

  2. npk_validation_30_reference.csv
     PointID + actual N, P, K values

  3. npk_validation_30_audit.csv
     PointID + chemistry + actual N/P/K values

Duplicate spectral scans are averaged by PointID.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


CHEMISTRY = ["pH", "Clay", "Silt", "Sand", "OC"]
TARGETS = ["N", "P", "K"]


def find_column(df, name):
    """Find a column without case or whitespace sensitivity."""
    for col in df.columns:
        if str(col).strip().lower() == name.lower():
            return col

    raise ValueError(
        f"Required column '{name}' was not found. "
        f"Available columns: {list(df.columns)}"
    )


def get_wavelength_columns(df):
    """Find exactly 4200 numeric wavelength columns."""

    bands = []

    for col in df.columns:
        try:
            wavelength = float(str(col).strip())

            if np.isfinite(wavelength):
                bands.append(col)

        except (ValueError, TypeError):
            continue

    bands.sort(key=lambda col: float(str(col).strip()))

    if len(bands) != 4200:
        raise ValueError(
            f"Expected 4200 spectral bands, found {len(bands)}"
        )

    return bands


def main():

    parser = argparse.ArgumentParser(
        description="Generate common NPK validation dataset"
    )

    parser.add_argument(
        "--chemistry",
        required=True,
        help="Path to lucas_npk_clean.csv"
    )

    parser.add_argument(
        "--spectra",
        required=True,
        help="Path to spectral CSV containing 4200 bands"
    )

    parser.add_argument(
        "--outdir",
        default=".",
        help="Output directory"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    chemistry_path = Path(args.chemistry).expanduser()
    spectra_path = Path(args.spectra).expanduser()
    output_dir = Path(args.outdir).expanduser()

    output_dir.mkdir(parents=True, exist_ok=True)

    if not chemistry_path.is_file():
        raise FileNotFoundError(chemistry_path)

    if not spectra_path.is_file():
        raise FileNotFoundError(spectra_path)

    print("\nLoading chemistry dataset...")
    master = pd.read_csv(chemistry_path, low_memory=False)

    print("Loading spectral dataset...")
    spectra = pd.read_csv(spectra_path, low_memory=False)

    # Find PointID columns
    master_id = find_column(master, "PointID")
    spectra_id = find_column(spectra, "PointID")

    master[master_id] = (
        master[master_id].astype("string").str.strip()
    )

    spectra[spectra_id] = (
        spectra[spectra_id].astype("string").str.strip()
    )

    # Find chemistry and target columns
    chemistry_map = {
        name: find_column(master, name)
        for name in CHEMISTRY
    }

    target_map = {
        name: find_column(master, name)
        for name in TARGETS
    }

    # Find the 4200 spectral columns
    bands = get_wavelength_columns(spectra)

    print(f"\nSpectral rows: {len(spectra)}")
    print(f"Spectral bands: {len(bands)}")
    print(
        "Unique spectral PointIDs:",
        spectra[spectra_id].nunique()
    )

    # Convert wavelength values to numeric
    spectra[bands] = spectra[bands].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Average duplicate spectral scans for each PointID
    print("\nAveraging replicate spectral scans...")

    spectra_mean = spectra.groupby(
        spectra_id,
        as_index=False,
        sort=True
    )[bands].mean()

    print(
        "Unique locations after averaging:",
        len(spectra_mean)
    )

    # Select required chemistry and target columns
    keep_columns = (
        [master_id]
        + list(chemistry_map.values())
        + list(target_map.values())
    )

    chemistry = master[keep_columns].copy()

    rename_map = {master_id: "PointID"}

    for name, col in chemistry_map.items():
        rename_map[col] = name

    for name, col in target_map.items():
        rename_map[col] = name

    chemistry = chemistry.rename(columns=rename_map)

    # Merge spectra and chemistry by PointID
    print("\nMatching spectra with chemistry data...")

    spectra_mean = spectra_mean.rename(
        columns={spectra_id: "PointID"}
    )

    merged = spectra_mean.merge(
        chemistry,
        on="PointID",
        how="inner",
        validate="one_to_one"
    )

    print("Matched locations:", len(merged))

    # Convert chemistry and target values to numeric
    required_columns = CHEMISTRY + TARGETS

    for col in required_columns:
        merged[col] = pd.to_numeric(
            merged[col],
            errors="coerce"
        )

    merged = merged.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Require complete chemistry and reference target values
    valid = merged.dropna(
        subset=required_columns
    ).copy()

    # Require at least some usable spectral values
    spectral_values = valid[bands].to_numpy(
        dtype=np.float64
    )

    usable_spectra = np.isfinite(
        spectral_values
    ).any(axis=1)

    valid = valid.loc[usable_spectra].copy()

    print(
        "Complete matched locations:",
        len(valid)
    )

    if len(valid) < args.samples:
        raise ValueError(
            f"Only {len(valid)} valid locations available; "
            f"requested {args.samples}"
        )

    # Select reproducible validation samples
    selected = valid.sample(
        n=args.samples,
        random_state=args.seed
    )

    selected = selected.sort_values(
        "PointID"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 1. Inference inputs
    # --------------------------------------------------

    # IMPORTANT:
    # Do not include PointID or actual N/P/K in model inputs.

    input_columns = bands + CHEMISTRY

    inputs = selected[input_columns].copy()

    inputs_file = (
        output_dir /
        f"npk_validation_{args.samples}_inputs.csv"
    )

    inputs.to_csv(
        inputs_file,
        index=False,
        float_format="%.9g"
    )

    # --------------------------------------------------
    # 2. Reference NPK values
    # --------------------------------------------------

    reference = selected[
        ["PointID"] + TARGETS
    ].copy()

    reference_file = (
        output_dir /
        f"npk_validation_{args.samples}_reference.csv"
    )

    reference.to_csv(
        reference_file,
        index=False,
        float_format="%.9g"
    )

    # --------------------------------------------------
    # 3. Audit file
    # --------------------------------------------------

    audit = selected[
        ["PointID"] + CHEMISTRY + TARGETS
    ].copy()

    audit_file = (
        output_dir /
        f"npk_validation_{args.samples}_audit.csv"
    )

    audit.to_csv(
        audit_file,
        index=False,
        float_format="%.9g"
    )

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    print("\n======================================")
    print("VALIDATION DATASET CREATED")
    print("======================================")

    print("Selected samples:", len(selected))
    print("Random seed:", args.seed)

    print("Input shape:", inputs.shape)
    print("Reference shape:", reference.shape)
    print("Audit shape:", audit.shape)

    print("\nGenerated files:")
    print(inputs_file)
    print(reference_file)
    print(audit_file)

    print("\nInput columns:")
    print("4200 spectral bands")
    print("5 chemistry features:", CHEMISTRY)

    print("\nReference columns:")
    print(["PointID"] + TARGETS)

    print("\nValidation dataset generation complete.")


if __name__ == "__main__":
    main()
