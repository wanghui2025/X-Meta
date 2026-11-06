#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from gutclip.utils.feature_align import align_features_with_tree


def _load_table(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if ext in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _load_otu_list(path: str) -> List[str]:
    df = pd.read_csv(path, header=None)
    if df.shape[0] == 1:
        return df.iloc[0].astype(str).tolist()
    if df.shape[1] == 1:
        return df.iloc[:, 0].astype(str).tolist()
    return df.astype(str).iloc[0].tolist()


def _bin_matrix(data: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    num_bins = len(bin_edges) - 1
    binned = np.zeros_like(data, dtype=np.int64)
    mask = data > 1e-6
    if mask.any():
        bins = np.digitize(data[mask], bin_edges)
        bins = np.clip(bins, 1, num_bins)
        binned[mask] = bins
    return binned


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_state_dict(path: str) -> dict:
    def _clean(keys: dict) -> dict:
        cleaned = {}
        for k, v in keys.items():
            name = k
            for prefix in ("module.", "model.", "encoder."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            if name.startswith("decoder."):
                continue
            cleaned[name] = v
        return cleaned

    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        elif "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
    return _clean(state)


def _parse_list(values: Optional[Iterable[str]]) -> Optional[List[str]]:
    if not values:
        return None
    return [str(v) for v in values]


def _normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def _resolve_paths(args, data_cfg: dict) -> tuple[str, str, Optional[str], Optional[str]]:
    feature_path = args.feature_path or data_cfg.get("feature_path")
    bin_edges_path = args.bin_edges_path or data_cfg.get("bin_edges_path")
    otu_csv = args.otu_csv or data_cfg.get("otu_csv")
    newick_path = args.newick_path or data_cfg.get("newick_path")
    if not feature_path:
        raise ValueError("feature_path is required (set via --feature_path or data.feature_path).")
    if not bin_edges_path:
        raise ValueError("bin_edges_path is required (set via --bin_edges_path or data.bin_edges_path).")
    return feature_path, bin_edges_path, otu_csv, newick_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract embeddings from XMeta MAE encoder")
    ap.add_argument("--ckpt", required=True, help="Path to MAE encoder checkpoint (.pth)")
    ap.add_argument("--config", required=True, help="Config YAML used for pretraining")
    ap.add_argument("--out_dir", required=True, help="Directory to save embeddings")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument(
        "--mode",
        choices=["cls", "embed", "node"],
        default="cls",
        help="cls: raw CLS feature; embed: alignment head; node: per-OTU embeddings",
    )
    ap.add_argument("--l2_normalize", action="store_true", help="Apply L2 normalization to outputs")
    ap.add_argument("--feature_path", type=str, default=None, help="Override feature table path")
    ap.add_argument("--bin_edges_path", type=str, default=None, help="Override bin edges path")
    ap.add_argument("--otu_csv", type=str, default=None, help="Override OTU list csv")
    ap.add_argument("--newick_path", type=str, default=None, help="Override newick path")
    ap.add_argument("--to_csv", action="store_true", help="Also save embeddings.csv (cls/embed only)")
    ap.add_argument("--hidden_dim", type=int, default=None, help="Override model hidden_dim")
    ap.add_argument("--num_layers", type=int, default=None, help="Override model num_layers")
    ap.add_argument("--num_heads", type=int, default=None, help="Override model num_heads")
    ap.add_argument("--dropout", type=float, default=None, help="Override model dropout_rate")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})

    feature_path, bin_edges_path, otu_csv, newick_path = _resolve_paths(args, data_cfg)

    df = _load_table(feature_path)
    if "sample_id" in df.columns:
        df = df.set_index("sample_id")
    df_index = df.index.astype(str)

    if newick_path:
        df = align_features_with_tree(df, newick_path)
    elif otu_csv:
        otu_list = _load_otu_list(otu_csv)
        df = df.reindex(columns=list(otu_list), fill_value=0.0)

    bin_edges = np.load(bin_edges_path)
    binned = _bin_matrix(df.to_numpy(dtype=np.float32, copy=False), bin_edges)
    feature_names = list(df.columns)

    from importlib.util import spec_from_file_location, module_from_spec

    model_path = Path(__file__).resolve().parents[1] / "gutclip" / "models" / "taxa_flat_attn_model.py"
    spec = spec_from_file_location("taxa_flat_attn_model", str(model_path))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    TaxaAttentionEncoder = mod.TaxaAttentionEncoder

    hidden_dim = args.hidden_dim or model_cfg.get("hidden_dim", 128)
    num_layers = args.num_layers or model_cfg.get("num_layers", 4)
    num_heads = args.num_heads or model_cfg.get("num_heads", 4)
    dropout = args.dropout if args.dropout is not None else model_cfg.get("dropout", 0.1)

    model = TaxaAttentionEncoder(
        num_otus=binned.shape[1],
        num_bins=len(bin_edges) - 1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout,
    )
    state = _load_state_dict(args.ckpt)
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    outputs = []
    node_outputs = []
    with torch.no_grad():
        for i in range(0, binned.shape[0], args.batch_size):
            batch = torch.from_numpy(binned[i : i + args.batch_size]).long().to(device)
            if args.mode == "embed":
                out = model(batch, mode="embed")
                outputs.append(out.cpu())
            elif args.mode == "node":
                cls_out, node_emb = model(batch, mode="feat", return_node_emb=True)
                node_outputs.append(node_emb.cpu())
                outputs.append(cls_out.cpu())
            else:
                out = model(batch, mode="feat")
                outputs.append(out.cpu())

    emb = torch.cat(outputs, dim=0).numpy()
    node_emb = None
    if args.mode == "node":
        node_emb = torch.cat(node_outputs, dim=0).numpy()

    if args.l2_normalize:
        emb = _normalize(emb)
        if node_emb is not None:
            node_emb = _normalize(node_emb)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "embeddings": torch.from_numpy(emb),
        "sample_ids": df_index.tolist(),
        "mode": args.mode,
        "feature_names": feature_names,
        "config": {
            "ckpt": args.ckpt,
            "config": args.config,
            "mode": args.mode,
            "l2_normalize": args.l2_normalize,
            "bin_edges_path": bin_edges_path,
            "feature_path": feature_path,
        },
    }
    if node_emb is not None:
        result["node_embeddings"] = torch.from_numpy(node_emb)

    torch.save(result, out_dir / "embeddings.pt")
    np.save(out_dir / "embeddings.npy", emb)

    if args.to_csv and args.mode != "node":
        pd.DataFrame(emb, index=df_index).to_csv(out_dir / "embeddings.csv")

    meta = {
        "n_samples": int(emb.shape[0]),
        "n_features": int(emb.shape[1]) if emb.ndim == 2 else None,
        "mode": args.mode,
        "has_node_embeddings": node_emb is not None,
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Saved embeddings to {out_dir}")


if __name__ == "__main__":
    main()
