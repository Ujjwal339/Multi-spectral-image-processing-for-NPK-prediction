import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from npk_validation import (
    assert_group_disjoint,
    grouped_paired_permutation_test,
    source_has_insecure_tls_override,
    validate_wavelength_schema,
    write_oof_csv,
)


class SpectralSchemaTests(unittest.TestCase):
    def test_accepts_full_ordered_schema(self):
        bands = [str(x) for x in np.linspace(400, 2499.5, 4200)]
        vals = validate_wavelength_schema(bands)
        self.assertEqual(len(vals), 4200)
        self.assertLess(vals[0], vals[-1])

    def test_rejects_missing_high_wavelength_endpoint(self):
        bands = [str(x) for x in np.linspace(400, 2490, 4200)]
        with self.assertRaisesRegex(ValueError, "ends too early"):
            validate_wavelength_schema(bands)

    def test_rejects_country_file_band_mismatch(self):
        ref = [str(x) for x in np.linspace(400, 2499.5, 4200)]
        other = ref.copy()
        other[-1] = "2499.25"
        with self.assertRaisesRegex(ValueError, "schema mismatch|ends too early"):
            validate_wavelength_schema(other, reference_columns=ref)

    def test_rejects_duplicate_or_unsorted_wavelengths(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing|Duplicate"):
            validate_wavelength_schema(["400", "401", "401"], expected_count=None,
                                       expected_min_nm=None, expected_max_nm=None)


class GroupSplitTests(unittest.TestCase):
    def test_disjoint_partitions_pass(self):
        groups = np.array(["A", "A", "B", "B", "C", "C"])
        assert_group_disjoint(groups, [0, 1], [2, 3], [4, 5], fold=1)

    def test_group_leakage_fails(self):
        groups = np.array(["A", "A", "B", "B", "C", "C"])
        with self.assertRaisesRegex(RuntimeError, "Group leakage"):
            assert_group_disjoint(groups, [0, 1], [1, 2], [4, 5], fold=2)


class CsvTests(unittest.TestCase):
    def test_csv_roundtrip_is_comma_delimited_without_index(self):
        df = pd.DataFrame({"PointID": ["p1", "p2"], "country": ["AT", "ES"],
                           "target": ["N", "N"], "true_value": [1.0, 2.0],
                           "predicted_value": [1.1, 1.9]})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "oof.csv"
            write_oof_csv(df, path)
            loaded = pd.read_csv(path)
            self.assertEqual(list(loaded.columns), list(df.columns))
            self.assertEqual(len(loaded), len(df))
            self.assertNotIn("Unnamed: 0", loaded.columns)
            self.assertIn(",", path.read_text().splitlines()[0])


class PermutationTests(unittest.TestCase):
    @staticmethod
    def make_model(preds):
        rows = []
        for country_i, country in enumerate(["AT", "ES", "FR", "DE"]):
            for j in range(3):
                truth = float(country_i + j + 1)
                rows.append({"PointID": f"{country}-{j}", "country": country,
                             "target": "N", "true_value": truth,
                             "predicted_value": preds(country_i, j, truth)})
        return pd.DataFrame(rows)

    def test_paired_country_block_permutation_reports_expected_direction(self):
        better = self.make_model(lambda _c, _j, y: y + 0.1)
        worse = self.make_model(lambda _c, _j, y: y + 1.0)
        result = grouped_paired_permutation_test(better, worse, target="N")
        self.assertLess(result["country_weighted_mae_difference_a_minus_b"], 0)
        self.assertEqual(result["countries"], 4)
        self.assertEqual(result["method"], "exact country-block sign-flip")
        self.assertLessEqual(result["p_value_two_sided"], 1.0)

    def test_unpaired_rows_are_not_silently_compared(self):
        a = self.make_model(lambda _c, _j, y: y + 0.1)
        b = self.make_model(lambda _c, _j, y: y + 1.0).iloc[:-1]
        with self.assertRaises((ValueError, pd.errors.MergeError)):
            grouped_paired_permutation_test(a, b, target="N")


class SecurityPolicyTests(unittest.TestCase):
    def test_training_source_does_not_disable_tls_verification(self):
        source = Path(__file__).resolve().parents[1] / "train_cnn_v3_5_hardened.py"
        self.assertFalse(source_has_insecure_tls_override(source))


if __name__ == "__main__":
    unittest.main(verbosity=2)
