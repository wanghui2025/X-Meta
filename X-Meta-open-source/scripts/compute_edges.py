#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate shared quantile bins from an abundance table.")
    parser.add_argument("--count_matrix", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="quantile_bin_edges.npy")
    parser.add_argument("--num_bins", type=int, default=100)
    args = parser.parse_args()

    if args.num_bins < 1:
        parser.error("--num_bins must be positive")

    print(f"Loading {args.count_matrix}...")
    sep = "\t" if Path(args.count_matrix).suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(args.count_matrix, sep=sep, index_col=0)

    data = df.to_numpy(dtype=np.float64).ravel()
    if data.size == 0 or not np.isfinite(data).all() or (data < 0).any():
        parser.error("Expected a nonempty, finite, nonnegative samples-by-taxa table")
    nonzero_data = data[data > 1e-6]
    if nonzero_data.size == 0:
        parser.error("No abundance values exceed the operational zero threshold (1e-6)")

    print(f"Total Values: {len(data)}")
    print(
        f"Non-zero Values: {len(nonzero_data)} "
        f"(Sparsity: {1 - len(nonzero_data) / len(data):.2%})"
    )

    # Keep the existing quantile/endpoint convention. Duplicate quantiles can
    # reduce the effective number of bins; consumers use len(bin_edges) - 1.
    q = np.linspace(0, 1, args.num_bins + 1)
    bin_edges = np.quantile(nonzero_data, q)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        parser.error("At least two distinct nonzero abundances are needed to estimate bins")

    bin_edges[0] -= 1e-3
    bin_edges[-1] += 1e-3

    print(f"Generated {len(bin_edges) - 1} effective non-zero bins.")
    print(f"Range: {bin_edges[0]:.4f} -> {bin_edges[-1]:.4f}")

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.save_path, bin_edges)
    print(f"Saved to {args.save_path}")


if __name__ == "__main__":
    main()
