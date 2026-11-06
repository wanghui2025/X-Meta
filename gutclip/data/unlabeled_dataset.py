import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from gutclip.utils import align_features_with_tree


def _load_table(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if ext in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


class XMetaBinningDataset(Dataset):
    def __init__(
        self,
        feature_path: str,
        bin_edges_path: str,
        tree_features_list: Optional[Sequence[str]] = None,
        newick_path: Optional[str] = None,
    ) -> None:
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"feature_path not found: {feature_path}")

        df = _load_table(feature_path)
        if "sample_id" in df.columns:
            df = df.set_index("sample_id")

        if newick_path:
            df = align_features_with_tree(df, newick_path)
        elif tree_features_list is not None:
            df = df.reindex(columns=list(tree_features_list), fill_value=0.0)

        if not os.path.exists(bin_edges_path):
            raise FileNotFoundError(
                f"bin_edges_path not found: {bin_edges_path}. "
                "Please run compute_edges.py first."
            )

        self.bin_edges = np.load(bin_edges_path)
        self.num_bins = len(self.bin_edges) - 1

        self.data = df.to_numpy(dtype=np.float32, copy=False)
        self.feature_names = list(df.columns)

        print(f"Dataset Loaded. Shape: {self.data.shape}. Using {self.num_bins} non-zero bins.")

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        row = self.data[idx]

        binned_row = torch.zeros(len(row), dtype=torch.long)
        mask_nonzero = row > 1e-6

        if mask_nonzero.any():
            vals = row[mask_nonzero]
            bins = np.digitize(vals, self.bin_edges)
            bins = np.clip(bins, 1, self.num_bins)
            binned_row[mask_nonzero] = torch.from_numpy(bins)

        return binned_row


XMetaUnlabeledDataset = XMetaBinningDataset
