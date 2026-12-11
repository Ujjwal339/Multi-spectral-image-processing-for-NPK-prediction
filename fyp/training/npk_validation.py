"""Validation helpers for robust LUCAS spectral NPK experiments.

These functions are deliberately independent of PyTorch so they can be tested
quickly on CPU without loading the dataset or training a model.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def wavelength_values(columns: Sequence[object]) -> np.ndarray:
    """Parse numeric wavelength headers and reject duplicates/non-monotonic order."""
    vals = []
    for col in columns:
        try:
            value = float(str(col).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric wavelength header: {col!r}") from exc
        if not np.isfinite(value):
            raise ValueError(f"Non-finite wavelength header: {col!r}")
        vals.append(value)
    out = np.asarray(vals, dtype=float)
    if out.size == 0:
        raise ValueError("No wavelength columns found.")
    if len(np.unique(out)) != len(out):
        raise ValueError("Duplicate wavelength headers detected.")
    if np.any(np.diff(out) <= 0):
        raise ValueError("Wavelength columns must be strictly increasing.")
    return out


def validate_wavelength_schema(
    columns: Sequence[object],
    reference_columns: Sequence[object] | None = None,
    *,
    expected_count: int | None = 4200,
    expected_min_nm: float | None = 400.0,
    expected_max_nm: float | None = 2499.5,
    range_tolerance_nm: float = 1.0,
) -> np.ndarray:
    """Validate band count, full range, order and agreement with a reference file.

    The reference schema catches per-country files missing one endpoint or
    interior bands. Expected LUCAS defaults are configurable/disableable for
    alternative sensors via None.
    """
    vals = wavelength_values(columns)
    if expected_count is not None and len(vals) != expected_count:
        raise ValueError(f"Expected {expected_count} wavelength bands; found {len(vals)}.")
    if expected_min_nm is not None and vals[0] > expected_min_nm + range_tolerance_nm:
        raise ValueError(
            f"Spectral range starts too late ({vals[0]:g} nm); expected coverage near {expected_min_nm:g} nm."
        )
    if expected_max_nm is not None and vals[-1] < expected_max_nm - range_tolerance_nm:
        raise ValueError(
            f"Spectral range ends too early ({vals[-1]:g} nm); expected coverage near {expected_max_nm:g} nm."
        )
    if reference_columns is not None:
        ref = wavelength_values(reference_columns)
        if len(vals) != len(ref) or not np.allclose(vals, ref, rtol=0.0, atol=1e-6):
            raise ValueError(
                "Spectral wavelength schema mismatch: country files must have the same "
                "band count, wavelengths and order; refusing silent partial-band alignment."
            )
    return vals


def assert_group_disjoint(groups, train_idx, val_idx, test_idx, *, fold: int | str = "?") -> None:
    """Raise if any group appears in more than one of train/validation/test."""
    groups = np.asarray(groups).astype(str)
    partitions = {
        "train": set(groups[np.asarray(train_idx, dtype=int)]),
        "validation": set(groups[np.asarray(val_idx, dtype=int)]),
        "test": set(groups[np.asarray(test_idx, dtype=int)]),
    }
    names = list(partitions)
    overlaps = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = partitions[left] & partitions[right]
            if common:
                overlaps.append(f"{left}/{right}={sorted(common)}")
    if overlaps:
        raise RuntimeError(f"Group leakage in fold {fold}: " + "; ".join(overlaps))


def write_oof_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a conventional comma-delimited OOF CSV without an implicit index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, sep=",")
    # Validate the on-disk format before replacing the destination.
    roundtrip = pd.read_csv(tmp)
    if list(roundtrip.columns) != list(frame.columns) or len(roundtrip) != len(frame):
        tmp.unlink(missing_ok=True)
        raise IOError("OOF CSV round-trip validation failed; output was not replaced.")
    tmp.replace(path)


def grouped_paired_permutation_test(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    *,
    target: str,
    n_permutations: int = 20_000,
    seed: int = 42,
) -> dict:
    """Compare two OOF models using a country-block paired permutation test.

    Input frames must each have PointID, country, target, true_value and
    predicted_value. The statistic is mean absolute-error(A) minus MAE(B).
    Paired per-sample error differences are averaged within country; signs are
    flipped by country block, avoiding the invalid one-group-vs-original-group
    quantile permutation pattern found in the audited repository.
    Negative difference favors model A. Exact enumeration is used for <= 18
    countries; otherwise Monte Carlo sign flips with the +1 correction are used.
    """
    required = {"PointID", "country", "target", "true_value", "predicted_value"}
    for label, df in (("A", frame_a), ("B", frame_b)):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Model {label} OOF CSV missing columns: {sorted(missing)}")
    a = frame_a.loc[frame_a["target"] == target, list(required)].copy()
    b = frame_b.loc[frame_b["target"] == target, list(required)].copy()
    keys = ["PointID", "country", "target", "true_value"]
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError("OOF inputs contain duplicate sample/target keys.")
    paired = a.merge(b, on=keys, how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
    if not (paired["_merge"] == "both").all():
        raise ValueError("OOF models do not contain the exact same paired rows for this target.")
    paired = paired.drop(columns="_merge")
    if len(paired) < 2:
        raise ValueError(f"Need at least two paired OOF rows for target {target!r}.")
    err_a = np.abs(pd.to_numeric(paired["true_value"], errors="raise") - pd.to_numeric(paired["predicted_value_a"], errors="raise"))
    err_b = np.abs(pd.to_numeric(paired["true_value"], errors="raise") - pd.to_numeric(paired["predicted_value_b"], errors="raise"))
    if not np.isfinite(err_a).all() or not np.isfinite(err_b).all():
        raise ValueError("OOF predictions contain non-finite values; clean them before comparison.")
    paired["delta"] = err_a.to_numpy() - err_b.to_numpy()
    country_delta = paired.groupby("country", sort=True)["delta"].mean().to_numpy(float)
    if len(country_delta) < 2:
        raise ValueError("Country-block test requires at least two countries.")
    observed = float(country_delta.mean())
    k = len(country_delta)
    rng = np.random.default_rng(seed)
    if k <= 18:
        # Enumerate every possible country-level sign assignment.
        signs = np.array([[1 if (mask >> j) & 1 else -1 for j in range(k)] for mask in range(1 << k)], dtype=float)
        perm_stats = (signs * country_delta[None, :]).mean(axis=1)
        p_value = float(np.mean(np.abs(perm_stats) >= abs(observed) - 1e-15))
        method = "exact country-block sign-flip"
        n_used = len(perm_stats)
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, k))
        perm_stats = (signs * country_delta[None, :]).mean(axis=1)
        p_value = float((1 + np.sum(np.abs(perm_stats) >= abs(observed))) / (n_permutations + 1))
        method = "Monte Carlo country-block sign-flip (+1 correction)"
        n_used = n_permutations
    return {
        "target": target,
        "paired_rows": int(len(paired)),
        "countries": int(k),
        "mae_a": float(err_a.mean()),
        "mae_b": float(err_b.mean()),
        "country_weighted_mae_difference_a_minus_b": observed,
        "p_value_two_sided": p_value,
        "method": method,
        "permutations": int(n_used),
        "interpretation": "negative favors model A; positive favors model B",
    }


def source_has_insecure_tls_override(path: str | Path) -> bool:
    """Simple policy check: project code must not globally disable TLS checks."""
    source = Path(path).read_text(encoding="utf-8")
    patterns = (
        r"ssl\._create_default_https_context\s*=",
        r"ssl\._create_unverified_context\s*\(",
        r"verify\s*=\s*False",
    )
    return any(re.search(pattern, source) for pattern in patterns)
