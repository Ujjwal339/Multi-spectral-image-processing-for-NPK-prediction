#!/usr/bin/env python3
"""Country-block paired permutation test for two NPK CNN OOF CSVs."""
import argparse
import json
import pandas as pd
from npk_validation import grouped_paired_permutation_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_a_csv")
    parser.add_argument("model_b_csv")
    parser.add_argument("--target", choices=["N", "P", "K"], required=True)
    parser.add_argument("--permutations", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    a = pd.read_csv(args.model_a_csv)
    b = pd.read_csv(args.model_b_csv)
    result = grouped_paired_permutation_test(
        a, b, target=args.target, n_permutations=args.permutations, seed=args.seed
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
