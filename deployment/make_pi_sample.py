
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path.home() / "Soil_NPK" / "fyp_env"

MASTER_CSV = ROOT / "lucas_npk_clean.csv"
OUTPUT_CSV = ROOT / "pi_soil_sample.csv"

SPECTRA_DIR_CANDIDATES = [
    ROOT / "LUCAS2015_spectra" / "LUCAS2015_Soil_Spectra_EU28",
    ROOT / "LUCAS2015_Soil_Spectra_EU28",
    ROOT / "data" / "LUCAS2015_spectra" / "LUCAS2015_Soil_Spectra_EU28",

    ROOT.parent / "LUCAS2015_spectra" / "LUCAS2015_Soil_Spectra_EU28",
    ROOT.parent / "LUCAS2015_Soil_Spectra_EU28",
    ROOT.parent / "data" / "LUCAS2015_spectra" / "LUCAS2015_Soil_Spectra_EU28",
]

# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def find_column(df, name):
    """Find a column without depending on capitalization or spaces."""
    for col in df.columns:
        if str(col).strip().lower() == name.lower():
            return col
    return None


def get_wavelength_columns(df):
    """Return numeric wavelength columns in ascending order."""
    cols = []

    for col in df.columns:
        try:
            wavelength = float(str(col).strip())
            if np.isfinite(wavelength):
                cols.append(col)
        except (ValueError, TypeError):
            continue

    return sorted(cols, key=lambda c: float(str(c).strip()))


def find_spectra_directory():
    """Find the first existing directory from the candidate paths."""
    for path in SPECTRA_DIR_CANDIDATES:
        if path.is_dir():
            print(f"Spectra directory found:\n{path}")
            return path

    checked = "\n".join(str(p) for p in SPECTRA_DIR_CANDIDATES)
    raise FileNotFoundError(
        "Could not find the LUCAS spectra directory.\n"
        "Directories checked:\n" + checked
    )


# --------------------------------------------------
# 3. Load master chemistry data
# --------------------------------------------------

def main():
    if not MASTER_CSV.is_file():
        raise FileNotFoundError(
            f"Master CSV not found: {MASTER_CSV}"
        )

    spectra_dir = find_spectra_directory()

    print("\nLoading master chemistry CSV...")
    master = pd.read_csv(MASTER_CSV, low_memory=False)

    master_id = find_column(master, "PointID")

    if master_id is None:
        raise ValueError(
            "The master CSV does not contain a PointID column."
        )

    master[master_id] = (
        master[master_id].astype("string").str.strip()
    )

    chemistry_names = ["pH", "Clay", "Silt", "Sand", "OC"]

    chemistry_columns = {}

    for name in chemistry_names:
        col = find_column(master, name)
        if col is None:
            raise ValueError(
                f"Required chemistry column {name!r} "
                f"is missing from {MASTER_CSV}"
            )
        chemistry_columns[name] = col

    # --------------------------------------------------
    # 4. Search spectral CSV files
    # --------------------------------------------------

    files = sorted(
        list(spectra_dir.glob("*.csv"))
        + list(spectra_dir.glob("*.CSV"))
    )

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {spectra_dir}"
        )

    print(f"Found {len(files)} spectral CSV file(s).")
    print("Searching for a spectrum matching the chemistry data...")

    for file_path in files:
        print(f"\nChecking: {file_path.name}")

        try:
            spectra = pd.read_csv(file_path, low_memory=False)
        except Exception as exc:
            print(f"Skipping unreadable file: {exc}")
            continue

        spectra_id = find_column(spectra, "PointID")

        if spectra_id is None:
            print("Skipped: no PointID column.")
            continue

        bands = get_wavelength_columns(spectra)

        if len(bands) != 4200:
            print(
                f"Skipped: found {len(bands)} numeric "
                "columns, expected 4200 wavelength bands."
            )
            continue

        spectra[spectra_id] = (
            spectra[spectra_id].astype("string").str.strip()
        )

        # Merge on PointID to associate spectra with chemistry.
        # Keep the spectral data in memory only for this file.
        merged = spectra.merge(
            master,
            left_on=spectra_id,
            right_on=master_id,
            how="inner",
            suffixes=("_spectra", "_master"),
        )

        if merged.empty:
            print("Skipped: no matching PointID values.")
            continue

        # Resolve chemistry columns after the merge.
        resolved_chemistry = {}

        for name in chemistry_names:
            candidates = [
                c for c in merged.columns
                if str(c).strip().lower() == name.lower()
            ]

            if not candidates:
                # Check suffixed columns in case of duplicate names.
                candidates = [
                    c for c in merged.columns
                    if str(c).strip().lower().startswith(
                        name.lower() + "_"
                    )
                ]

            # Prefer the chemistry column originating from master data.
            preferred = [
                c for c in candidates
                if c.endswith("_master")
            ]

            if preferred:
                resolved_chemistry[name] = preferred[0]
            elif candidates:
                resolved_chemistry[name] = candidates[0]
            else:
                raise ValueError(
                    f"Could not resolve chemistry field {name!r} "
                    f"after merging {file_path.name}."
                )

        # --------------------------------------------------
        # 5. Select one usable sample
        # --------------------------------------------------

        for _, row in merged.iterrows():
            chemistry_values = {}

            valid_chemistry = True

            for name, col in resolved_chemistry.items():
                try:
                    value = float(row[col])
                except (TypeError, ValueError):
                    valid_chemistry = False
                    break

                if not np.isfinite(value):
                    valid_chemistry = False
                    break

                chemistry_values[name] = value

            if not valid_chemistry:
                continue

            spectrum = pd.to_numeric(
                row[bands], errors="coerce"
            ).to_numpy(dtype=np.float32)

            # Do not silently replace missing spectral bands here.
            # The model's inference preprocessing should handle them.
            if not np.isfinite(spectrum).any():
                continue

            # Preserve the original wavelength column names.
            sample = {
                str(col): row[col]
                for col in bands
            }

            # Append chemistry features expected by the model.
            sample.update(chemistry_values)

            pd.DataFrame([sample]).to_csv(
                OUTPUT_CSV, index=False
            )

            print("\nSUCCESS: Sample CSV created.")
            print(f"Output: {OUTPUT_CSV}")
            print(f"Source file: {file_path}")
            print(f"Matched PointID: {row[spectra_id]}")
            print(f"Spectral bands: {len(bands)}")
            print(f"Chemistry fields: {', '.join(chemistry_names)}")
            print(f"Output columns: {len(sample)}")

            return

    raise RuntimeError(
        "No sample with matching PointID, 4200 wavelength bands, "
        "and complete chemistry fields was found. "
        "Check the spectral file format and PointID values."
    )


if __name__ == "__main__":
    main()
