import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from gutclip.utils.feature_align import align_features_with_tree


def _load_feature_names(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"feature_names not found: {path}")
    with p.open("r", encoding="utf-8") as f:
        names = json.load(f)
    return [str(n) for n in names]


def _load_abundance_table(
    feature_path: str,
    newick_path: Optional[str],
    otu_csv: Optional[str],
    feature_names_path: Optional[str],
) -> pd.DataFrame:
    ext = Path(feature_path).suffix.lower()
    if ext in {".parquet", ".pq"}:
        df = pd.read_parquet(feature_path)
    elif ext in {".tsv", ".txt"}:
        df = pd.read_csv(feature_path, sep="\t")
    else:
        df = pd.read_csv(feature_path)

    if "sample_id" in df.columns:
        df = df.set_index("sample_id")

    if newick_path:
        df = align_features_with_tree(df, newick_path)
    elif feature_names_path:
        names = _load_feature_names(feature_names_path)
        df = df.reindex(columns=list(names), fill_value=0.0)
    elif otu_csv:
        otu_df = pd.read_csv(otu_csv, header=None)
        if otu_df.shape[0] == 1:
            otu_list = otu_df.iloc[0].astype(str).tolist()
        elif otu_df.shape[1] == 1:
            otu_list = otu_df.iloc[:, 0].astype(str).tolist()
        else:
            otu_list = otu_df.astype(str).iloc[0].tolist()
        df = df.reindex(columns=list(otu_list), fill_value=0.0)
    return df


def _digitize_row(values: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    tokens = np.zeros(values.shape, dtype=np.int64)
    mask_nonzero = values > 1e-6
    if bin_edges.ndim == 1:
        num_bins = len(bin_edges) - 1
        bins = np.digitize(values[mask_nonzero], bin_edges)
        tokens[mask_nonzero] = np.clip(bins, 1, num_bins)
        return tokens

    # Per-feature bin edges: bin_edges.shape = (num_features, num_bins+1)
    if bin_edges.shape[0] != values.shape[0]:
        raise ValueError(f"bin_edges shape {bin_edges.shape} does not match feature length {values.shape[0]}")
    for index in np.flatnonzero(mask_nonzero):
        edges = bin_edges[index]
        num_bins = len(edges) - 1
        tokens[index] = np.clip(np.digitize(values[index], edges), 1, num_bins)
    return tokens


class PrecomputedChunkDataset(Dataset):
    """
    Dataset for DNA chunk embeddings (.pt) paired with online MAE inputs.

    Returns per-sample: chunk tensor (student input), mae_tokens (teacher input),
    and padding mask for chunks. If a teacher_map is provided, mae_tokens are
    still computed when possible but teacher latents can be read from the map.
    """

    def __init__(
        self,
        data_dir: str,
        teacher_map: Optional[Dict[str, torch.Tensor]] = None,
        file_ext: str = ".pt",
        max_chunks: int = 4096,
        mode: str = "random",
        mask_ratio: float = 0.0,
        min_chunks: int = 32,
        sample_filter: Optional[Iterable[str]] = None,
        feature_path: Optional[str] = None,
        bin_edges_path: Optional[str] = None,
        newick_path: Optional[str] = None,
        otu_csv: Optional[str] = None,
        feature_names: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.teacher_map = teacher_map or {}
        self.file_ext = file_ext
        self.max_chunks = max_chunks
        self.mode = mode
        self.mask_ratio = mask_ratio
        self.min_chunks = min_chunks

        allow = set(str(sid) for sid in sample_filter) if sample_filter is not None else None
        files = sorted(self.data_dir.glob(f"*{self.file_ext}"))
        if allow is not None:
            files = [p for p in files if p.stem in allow]

        # Filter by teacher_map if provided to avoid missing targets.
        if self.teacher_map:
            teacher_ids = set(str(k) for k in self.teacher_map.keys())
            files = [p for p in files if p.stem in teacher_ids]

        if not files:
            raise FileNotFoundError(f"No chunk files with ext {self.file_ext} found under {self.data_dir}")

        self.bin_edges: Optional[np.ndarray] = None
        self.mae_tokens: Dict[str, torch.Tensor] = {}
        if feature_path is None or bin_edges_path is None:
            if not self.teacher_map:
                raise ValueError("Online MAE requires feature_path and bin_edges_path when teacher_map is not provided.")
        else:
            df = _load_abundance_table(feature_path, newick_path, otu_csv, feature_names)
            df.index = df.index.astype(str)
            self.bin_edges = np.load(bin_edges_path)
            for sid, row in df.iterrows():
                tokens = _digitize_row(row.to_numpy(dtype=np.float32, copy=False), self.bin_edges)
                self.mae_tokens[sid] = torch.from_numpy(tokens)

        # Keep only samples that have both chunks and (if needed) tokens.
        if self.mae_tokens:
            files = [p for p in files if p.stem in self.mae_tokens]

        self.data_files: List[Path] = files
        self.sample_ids = [p.stem for p in self.data_files]

        if not self.data_files:
            raise FileNotFoundError("No paired chunk/abundance samples found for online MAE.")

    def __len__(self) -> int:
        return len(self.data_files)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        path = self.data_files[idx]
        sid = path.stem

        # Load (N, D) chunk embeddings on CPU to avoid dataloader GPU spikes.
        chunks: torch.Tensor = torch.load(path, map_location="cpu")
        if chunks.dim() != 2:
            raise ValueError(f"Expected 2D tensor in {path}, got shape {tuple(chunks.shape)}")

        # Random Set Masking: drop a fraction of chunks during training to reduce memorization.
        num_chunks = chunks.size(0)
        if self.mask_ratio > 0 and num_chunks > self.min_chunks:
            keep_ratio = 1.0 - self.mask_ratio
            num_keep = int(num_chunks * keep_ratio)
            num_keep = max(num_keep, self.min_chunks)
            idxs = torch.randperm(num_chunks)[:num_keep]
            chunks = chunks[idxs]
            num_chunks = chunks.size(0)

        if self.max_chunks and num_chunks > self.max_chunks:
            if self.mode == "random":
                idxs = torch.randperm(num_chunks)[: self.max_chunks]
                chunks = chunks[idxs]
            else:
                chunks = chunks[: self.max_chunks]

        out: Dict[str, object] = {
            "chunk": chunks,
            "sample_id": sid,
        }
        if sid in self.teacher_map:
            out["teacher"] = self.teacher_map[sid]
        if sid in self.mae_tokens:
            out["mae_tokens"] = self.mae_tokens[sid]
        return out

    @staticmethod
    def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
        chunk_list = [item["chunk"] for item in batch]  # type: ignore[index]
        padded_chunks = pad_sequence(chunk_list, batch_first=True, padding_value=0.0)

        lengths = torch.tensor([x.size(0) for x in chunk_list])
        bsz, max_len, _ = padded_chunks.shape
        pad_mask = torch.arange(max_len).expand(bsz, max_len) >= lengths.unsqueeze(1)

        out: Dict[str, object] = {
            "chunk": padded_chunks,
            "pad_mask": pad_mask,
            "sample_id": [item["sample_id"] for item in batch],
        }

        if all("teacher" in item for item in batch):
            teachers = [item["teacher"] for item in batch]
            out["teacher"] = torch.stack(teachers)

        if all("mae_tokens" in item for item in batch):
            tokens = [item["mae_tokens"] for item in batch]
            out["mae_tokens"] = torch.stack(tokens)

        return out
