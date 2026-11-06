import os
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from contextlib import suppress

from .dna_dataset import DNABERTEmbeddingDataset
from gutclip.diffusion import linear_beta_schedule, cosine_beta_schedule
from gutclip.utils import align_features_with_tree
import json

def _is_main_process() -> bool:
    """Return True for rank0 or non-distributed runs."""
    with suppress(Exception):
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    return True


def _load_table(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if ext in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)

class TreeDiffusionDataset(Dataset):
    """Pair precomputed DNA embeddings with abundance rows and optional metadata.

    The historical class name is retained for import compatibility. Only the
    flat abundance (``load_tree=False``) workflow is included in this release.
    """

    def __init__(
        self,
        dna_dataset: DNABERTEmbeddingDataset,
        *,
        load_tree: bool = False,
        abundance_table: Optional[Dict[str, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        meta_lookup: Optional[Dict[str, List[int]]] = None,
        meta_fields_num: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dna_dataset = dna_dataset
        self.dna_sid2idx = {}
        dna_sids = set()
        dna_raw_ids = getattr(dna_dataset, "sample_ids_raw", dna_dataset.sample_ids)
        for i, raw_sid in enumerate(dna_raw_ids):
            clean_id = self._normalize_sid(raw_sid)
            self.dna_sid2idx[clean_id] = i
            dna_sids.add(clean_id)

        self.load_tree = load_tree
        self.feature_names = feature_names or []

        if load_tree:
            raise ValueError("This release supports flat abundances only (load_tree=False).")
        if abundance_table is None:
            raise ValueError("abundance_table is required when load_tree=False")
        self.abundance_table = {self._normalize_sid(k): v for k, v in abundance_table.items()}
        abun_sids = set(self.abundance_table.keys())
        self.valid_sids = sorted(dna_sids & abun_sids)
        if not self.valid_sids:
            if _is_main_process():
                print("[ERROR] No paired samples found after normalization.")
                print(f"DNA samples (cleaned, top 5): {sorted(dna_sids)[:5]}")
                print(f"Abundance samples (cleaned, top 5): {sorted(abun_sids)[:5]}")
            raise AssertionError("No paired samples found!")
        # optional metadata lookup per sample_id -> List[int]
        self.meta_lookup = meta_lookup or {}
        self.meta_fields_num = meta_fields_num or 0

    # --------------------------------------------------
    def __len__(self):
        return len(self.valid_sids)

    # --------------------------------------------------
    def __getitem__(self, idx: int) -> Data:
        sid = self.valid_sids[idx]
        dna_rec = self.dna_dataset[self.dna_sid2idx[sid]]

        # ----- MAE-only / no-tree path -----
        arr = self.abundance_table[sid]
        if arr.ndim > 1:
            arr = arr[0]
        otu_abun = torch.from_numpy(arr).float()
        # always return meta_id (Unknown=0) to avoid dropping meta in collate
        meta_vec = [0] * self.meta_fields_num if self.meta_fields_num > 0 else []
        if self.meta_lookup and sid in self.meta_lookup:
            meta_vec = self.meta_lookup[sid]
        meta_ids = torch.tensor(meta_vec, dtype=torch.long) if meta_vec else None

        data = Data(
            dna = dna_rec["embedding"].float(),  # (L_i,768)
            otu_abundance = otu_abun,            # (num_otus,)
            sample_id = sid,
        )
        if meta_ids is not None:
            data.meta_id = meta_ids
        return data

    @staticmethod
    def _normalize_sid(sid: str) -> str:
        s = str(sid).strip()
        suffixes = [
            ".pt",
            ".metaphlan.out",
            ".rmhost.fq",
            ".rmhost",
            ".fastq.gz",
            ".fastq",
            ".fq",
        ]
        while True:
            original = s
            for suf in suffixes:
                if s.endswith(suf):
                    s = s[: -len(suf)]
            if s == original:
                break
        return s


class MAEOnlyCollate:
    """Collate for MAE-only path: pad DNA, bin abundance, stratified masking for DiT."""

    def __init__(
        self,
        bin_edges: torch.Tensor,
        zero_is_pad: bool = True,
        mask_nonzero_ratio: float = 0.6,
        mask_zero_ratio: float = 0.1,
        min_mask_nonzero: int = 1,
        nonzero_weight: float = 5.0,
        cfg_dropout_prob: float = 0.0,
    ):
        self.bin_edges = bin_edges.float()
        self.num_bins = self.bin_edges.numel() - 1
        self.zero_is_pad = zero_is_pad
        # stratified masking params
        self.mask_nonzero_ratio = float(mask_nonzero_ratio)
        self.mask_zero_ratio = float(mask_zero_ratio)
        self.min_mask_nonzero = int(min_mask_nonzero)
        self.nonzero_weight = float(nonzero_weight)
        self.cfg_dropout_prob = float(cfg_dropout_prob)

    def __call__(self, batch: List[Data]) -> Data:
        dna_list = [b.dna for b in batch]
        L_max = max(t.size(0) for t in dna_list)
        pad_dnas, pad_mask = [], []
        for t in dna_list:
            pad = (0, 0, 0, L_max - t.size(0))
            pad_dnas.append(F.pad(t, pad, value=0.0))
            m = torch.zeros(L_max, dtype=torch.bool)
            m[: t.size(0)] = True
            pad_mask.append(m)

        otu_abun = torch.stack([b.otu_abundance for b in batch], 0)  # (B, num_otus)
        meta_ids = None
        if all(hasattr(b, "meta_id") for b in batch):
            raw_meta = torch.stack([b.meta_id for b in batch], 0)  # (B, F)
            if self.cfg_dropout_prob > 0:
                B = raw_meta.size(0)
                drop_mask = (torch.rand(B, device=otu_abun.device) < self.cfg_dropout_prob).unsqueeze(-1)  # (B,1)
                zeros = torch.zeros_like(raw_meta)
                meta_ids = torch.where(drop_mask, zeros, raw_meta)
            else:
                meta_ids = raw_meta
        # stratified mask: focus on non-zero, small portion of zeros
        mask_missing = torch.zeros_like(otu_abun, dtype=torch.bool)
        mask_weight = torch.ones_like(otu_abun, dtype=torch.float32)
        for b in range(otu_abun.size(0)):
            row = otu_abun[b]
            nz_idx = torch.nonzero(row > 1e-9, as_tuple=False).flatten()
            z_idx = torch.nonzero(row <= 1e-9, as_tuple=False).flatten()

            # non-zero masking
            if nz_idx.numel() > 0:
                k_nz = int(max(self.min_mask_nonzero, self.mask_nonzero_ratio * nz_idx.numel()))
                k_nz = min(k_nz, nz_idx.numel())
                sel = nz_idx[torch.randperm(nz_idx.numel(), device=otu_abun.device)[:k_nz]]
                mask_missing[b, sel] = True
                mask_weight[b, sel] = self.nonzero_weight

            # zero masking (optional small portion)
            if z_idx.numel() > 0 and self.mask_zero_ratio > 0:
                k_z = int(self.mask_zero_ratio * z_idx.numel())
                if k_z > 0:
                    sel_z = z_idx[torch.randperm(z_idx.numel(), device=otu_abun.device)[:k_z]]
                    mask_missing[b, sel_z] = True

            # ensure at least one position masked
            if not mask_missing[b].any():
                if z_idx.numel() > 0:
                    mask_missing[b, z_idx[0]] = True
                elif nz_idx.numel() > 0:
                    mask_missing[b, nz_idx[0]] = True

        out = Data()
        out.dna = torch.stack(pad_dnas, 0)
        out.dna_pad_mask = torch.stack(pad_mask, 0)
        out.otu_abundance = otu_abun
        out.mask_missing = mask_missing
        out.mask_weight = mask_weight
        if meta_ids is not None:
            out.meta_id = meta_ids

        return out

class TreeDiffusionDataModule:

    @staticmethod
    def _normalize_sid(sid: str) -> str:
        s = str(sid).strip()
        suffixes = [
            ".pt",
            ".metaphlan.out",
            ".rmhost.fq",
            ".rmhost",
            ".fastq.gz",
            ".fastq",
            ".fq",
        ]
        while True:
            original = s
            for suf in suffixes:
                if s.endswith(suf):
                    s = s[: -len(suf)]
            if s == original:
                break
        return s

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg       = cfg
        self.data_cfg  = cfg["data"]
        self.world     = dist.get_world_size() if dist.is_initialized() else 1
        self.mae_only = self.data_cfg.get("type", "") == "mae_only"
        if not self.mae_only:
            raise ValueError("This release requires data.type=mae_only.")

        # ---------- betas ----------
        T = cfg["T"]
        if cfg.get("beta_schedule", "linear") == "cosine":
            self.betas = cosine_beta_schedule(T)  # 保持在 CPU
        else:
            self.betas = linear_beta_schedule(
                T, cfg["beta_start"], cfg["beta_end"]
            )  # 保持在 CPU

        self.collate_fn = None  # Initialized from the supplied bin edges in setup().

        # place-holders set in setup()
        self.train_set: Optional[TreeDiffusionDataset] = None
        self.val_set  : Optional[TreeDiffusionDataset] = None
        # metadata fields count (used in mae_only branch); default to 0 when metadata is absent
        self.meta_fields_num: int = 0

    # ------------------------------------------------------------------
    def setup(self, stage: Optional[str] = None):
        # ----- MAE-only + DNA，不构建树 -----
        feature_path   = self.data_cfg.get("feature_path") or os.path.join(self.data_cfg["tree_dir"], "count_matrix.tsv")
        bin_edges_path = self.data_cfg.get("bin_edges_path") or os.path.join(self.data_cfg["tree_dir"], "quantile_bin_edges.npy")
        otu_csv        = self.data_cfg.get("otu_csv") or os.path.join(self.data_cfg["tree_dir"], "otu.csv")
        newick_path    = self.data_cfg.get("newick_path")
        mae_feature_names_path = self.data_cfg.get("mae_feature_names")

        # ---- 加强表格加载，确保 sample_id 作为索引 ----
        df = _load_table(feature_path)
        if "sample_id" in df.columns:
            df = df.set_index("sample_id")
        elif "sid" in df.columns:
            df = df.set_index("sid")
        elif "run_accession" in df.columns:
            df = df.set_index("run_accession")

        if pd.api.types.is_integer_dtype(df.index) and len(df.columns) > 0:
            first_col_name = df.columns[0]
            if _is_main_process():
                print(f"[WARNING] No explicit 'sample_id' column found. Index is numeric.")
                print(f"[INFO] Forcing first column '{first_col_name}' as Sample Index.")
            df = df.set_index(first_col_name)

        # 统一清洗索引，保持与元数据划分时一致的后缀去除规则
        df.index = df.index.astype(str)
        df.index = df.index.str.replace(".metaphlan.out", "", regex=False)
        df.index = df.index.str.replace(".rmhost.fq", "", regex=False)
        df.index = df.index.str.replace(".pt", "", regex=False)

        if newick_path:
            df = align_features_with_tree(df, newick_path)
        elif otu_csv and os.path.exists(otu_csv):
            otu_list_df = pd.read_csv(otu_csv, header=None)
            if otu_list_df.shape[0] == 1:
                otu_list = otu_list_df.iloc[0].astype(str).tolist()
            else:
                otu_list = otu_list_df.iloc[:, 0].astype(str).tolist()
            df = df.reindex(columns=list(otu_list), fill_value=0.0)
        feature_names = list(df.columns)
        if df.index.duplicated().any():
            dup = df.index[df.index.duplicated()].unique().tolist()[:5]
            if _is_main_process():
                print(f"[WARN] Found duplicated sample_ids after cleaning; keeping first occurrence. Examples: {dup}")
            df = df[~df.index.duplicated(keep="first")]
        if mae_feature_names_path:
            if not os.path.exists(mae_feature_names_path):
                raise FileNotFoundError(f"mae_feature_names not found: {mae_feature_names_path}")
            # 支持 json / csv / txt 一行逗号分隔 / 每行一个
            if mae_feature_names_path.endswith(".json"):
                with open(mae_feature_names_path, "r") as f:
                    mae_feats = json.load(f)
            elif mae_feature_names_path.endswith((".csv", ".txt")):
                with open(mae_feature_names_path, "r") as f:
                    text = f.read().strip()
                if "," in text:
                    mae_feats = [t.strip() for t in text.split(",") if t.strip()]
                else:
                    mae_feats = [t.strip() for t in text.splitlines() if t.strip()]
            else:
                raise ValueError(f"Unsupported mae_feature_names format: {mae_feature_names_path}")
            if feature_names != mae_feats:
                raise ValueError(
                    "Feature order mismatch between dataset and MAE training features. "
                    f"len(dataset)={len(feature_names)} len(mae)={len(mae_feats)}"
                )

        if not os.path.exists(bin_edges_path):
            raise FileNotFoundError(f"bin_edges_path not found: {bin_edges_path}")
        bin_edges = np.load(bin_edges_path)
        num_bins = len(bin_edges) - 1
        if num_bins <= 0:
            raise ValueError(f"Invalid bin_edges at {bin_edges_path}")

        abundance_table = {sid: df.loc[sid].to_numpy(dtype=np.float32, copy=False) for sid in df.index}
        # handshake: feature order recorded for downstream assertion
        self.feature_names = feature_names

        # DNA datasets
        max_genes_mode = self.data_cfg.get("max_genes_mode", "random")
        val_max_genes_mode = self.data_cfg.get("max_genes_mode_val", max_genes_mode)
        train_dna = DNABERTEmbeddingDataset(
            meta_csv = self.data_cfg["train_meta"],
            dna_dir  = self.data_cfg["dna_dir"],
            dna_ext  = self.data_cfg.get("dna_ext", ".pt"),
            max_genes= self.data_cfg.get("max_genes"),
            max_genes_mode=max_genes_mode,
        )
        val_dna   = DNABERTEmbeddingDataset(
            meta_csv = self.data_cfg["val_meta"],
            dna_dir  = self.data_cfg["dna_dir"],
            dna_ext  = self.data_cfg.get("dna_ext", ".pt"),
            max_genes= self.data_cfg.get("max_genes"),
            max_genes_mode=val_max_genes_mode,
        )

        # optional metadata lookup
        meta_lookup = None
        meta_csv = self.data_cfg.get("meta_csv", None)
        meta_fields = self.data_cfg.get("meta_fields", ["age_bin", "sex", "country", "bmi_bin", "disease"])
        self.meta_maps = {}
        if meta_csv is not None and os.path.exists(meta_csv):
            df_meta = pd.read_csv(meta_csv)
            if "sample_id" not in df_meta.columns:
                raise ValueError("meta_csv must contain column 'sample_id'")
            df_meta["sample_id"] = df_meta["sample_id"].astype(str).apply(self._normalize_sid)
            df_meta = df_meta.set_index("sample_id")
            meta_lookup = {}
            for field in meta_fields:
                if field not in df_meta.columns:
                    continue
                vals = df_meta[field].astype(str).fillna("Unknown").unique().tolist()
                mapping = {"Unknown": 0}
                for v in vals:
                    if v not in mapping:
                        mapping[v] = len(mapping)
                self.meta_maps[field] = mapping
            for sid, row in df_meta.iterrows():
                ids = []
                for f in meta_fields:
                    m = self.meta_maps.get(f, None)
                    if m is None:
                        continue
                    val = str(row.get(f, "Unknown"))
                    ids.append(m.get(val, 0))
                if ids:
                    meta_lookup[sid] = ids
            self.meta_fields_num = len(meta_fields)

        self.train_set = TreeDiffusionDataset(
            train_dna,
            load_tree=False,
            abundance_table=abundance_table,
            feature_names=feature_names,
            meta_lookup=meta_lookup,
            meta_fields_num=self.meta_fields_num,
        )
        self.val_set   = TreeDiffusionDataset(
            val_dna,
            load_tree=False,
            abundance_table=abundance_table,
            feature_names=feature_names,
            meta_lookup=meta_lookup,
            meta_fields_num=self.meta_fields_num,
        )

        self.collate_fn = MAEOnlyCollate(
            torch.tensor(bin_edges, dtype=torch.float32),
            mask_nonzero_ratio = self.data_cfg.get("mask_nonzero_ratio", self.cfg.get("mask_nonzero_ratio", 0.6)),
            mask_zero_ratio    = self.data_cfg.get("mask_zero_ratio", self.cfg.get("mask_zero_ratio", 0.1)),
            min_mask_nonzero   = self.data_cfg.get("min_mask_nonzero", self.cfg.get("min_mask_nonzero", 1)),
            nonzero_weight     = self.data_cfg.get("mask_nonzero_weight", self.cfg.get("mask_nonzero_weight", 5.0)),
            cfg_dropout_prob   = self.cfg.get("cfg_dropout_prob", 0.0),
        )

    def _loader(self, ds, shuffle: bool):
        sampler = (
            DistributedSampler(ds, shuffle=shuffle) if self.world > 1 else None
        )
        num_workers = int(self.cfg.get("num_workers", 4))
        loader_options = {}
        if num_workers > 0:
            loader_options["prefetch_factor"] = self.cfg.get("prefetch_factor", 2)
        return DataLoader(
            ds,
            batch_size = self.cfg["train"]["batch_size"],
            shuffle    = False if sampler else shuffle,
            sampler    = sampler,
            num_workers=num_workers,
            pin_memory = self.cfg.get("pin_memory", False),
            **loader_options,
            collate_fn = self.collate_fn,
        )

    # Lightning-style hooks
    def train_dataloader(self): return self._loader(self.train_set, True)
    def val_dataloader  (self): return self._loader(self.val_set,   False)
