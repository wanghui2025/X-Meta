#!/usr/bin/env python
import argparse
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from gutclip.data import PrecomputedChunkDataset
from gutclip.models import ChunkAggregator
from gutclip.loss.xmeta_alignment_loss import XMetaAlignmentLoss
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.engine import ChunkDistillationTrainer
from gutclip.utils.feature_align import align_features_with_tree


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _apply_config(args: argparse.Namespace, cfg: Dict, defaults: Dict[str, object]) -> None:
    mapping = {
        ("data", "chunk_dir"): "chunk_dir",
        ("data", "file_ext"): "file_ext",
        ("data", "sample_filter"): "sample_filter",
        ("data", "train_meta"): "train_meta",
        ("data", "val_meta"): "val_meta",
        ("data", "tree_dir"): "tree_dir",
        ("data", "feature_path"): "feature_path",
        ("data", "bin_edges_path"): "bin_edges_path",
        ("data", "newick_path"): "newick_path",
        ("data", "otu_csv"): "otu_csv",
        ("data", "feature_names"): "feature_names",
        ("teacher_model", "mae_ckpt"): "mae_ckpt",
        ("teacher_model", "hidden_dim"): "mae_hidden_dim",
        ("teacher_model", "num_layers"): "mae_num_layers",
        ("teacher_model", "num_heads"): "mae_num_heads",
        ("teacher_model", "dropout"): "mae_dropout",
        ("train", "save_dir"): "save_dir",
        ("train", "epochs"): "epochs",
        ("train", "batch_size"): "batch_size",
        ("train", "num_workers"): "num_workers",
        ("train", "pin_memory"): "pin_memory",
        ("train", "lr"): "lr",
        ("train", "weight_decay"): "weight_decay",
        ("train", "grad_clip"): "grad_clip",
        ("train", "log_interval"): "log_interval",
        ("train", "save_every"): "save_every",
        ("train", "save_best"): "save_best",
        ("train", "amp"): "amp",
        ("train", "ddp_find_unused"): "ddp_find_unused",
        ("train", "seed"): "seed",
        ("train", "lr_scheduler"): "lr_scheduler",
        ("train", "lr_min"): "lr_min",
        ("train", "step_size"): "step_size",
        ("train", "gamma"): "gamma",
        ("train", "mask_ratio"): "mask_ratio",
        ("train", "min_chunks"): "min_chunks",
        ("model", "input_dim"): "input_dim",
        ("model", "hidden_dim"): "hidden_dim",
        ("model", "mae_latent_dim"): "mae_latent_dim",
        ("model", "num_heads"): "num_heads",
        ("model", "num_inds"): "num_inds",
        ("model", "dropout"): "dropout",
        ("loss", "temperature"): "temperature",
        ("loss", "mse_weight"): "mse_weight",
        ("loss", "rnc_weight"): "rnc_weight",
        ("loss", "cosine_weight"): "cosine_weight",
    }
    for keys, arg_name in mapping.items():
        val = cfg
        for k in keys:
            if not isinstance(val, dict) or k not in val:
                val = None
                break
            val = val[k]
        if val is None:
            continue
        if getattr(args, arg_name) == defaults.get(arg_name):
            setattr(args, arg_name, val)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill MAE latents from precomputed chunk embeddings.")
    parser.add_argument("--config", type=str, default="configs/examples/align.yaml", help="YAML config for data/model/train.")
    parser.add_argument("--chunk_dir", type=str, default=None, help="Directory of .pt chunk tensors.")
    parser.add_argument("--file_ext", type=str, default=".pt", help="Chunk file extension.")
    parser.add_argument("--sample_filter", type=str, default=None, help="Optional txt file with sample IDs to keep.")
    parser.add_argument("--train_meta", type=str, default=None, help="Optional train meta csv for sample IDs.")
    parser.add_argument("--val_meta", type=str, default=None, help="Optional val meta csv for sample IDs.")
    # Online teacher generation (MAE encoder)
    parser.add_argument("--tree_dir", type=str, default=None, help="Base dir containing count_matrix/newick/otu/edges.")
    parser.add_argument("--feature_path", type=str, default=None, help="Path to abundance table (csv/tsv/parquet).")
    parser.add_argument("--bin_edges_path", type=str, default=None, help="Path to MAE bin edges .npy.")
    parser.add_argument("--newick_path", type=str, default=None, help="Optional newick for column alignment.")
    parser.add_argument("--otu_csv", type=str, default=None, help="Optional OTU list csv for column alignment.")
    parser.add_argument("--feature_names", type=str, default=None, help="Optional feature_names.json to fix column order.")
    parser.add_argument("--mae_ckpt", type=str, default=None, help="MAE checkpoint for online teacher.")
    parser.add_argument("--mae_hidden_dim", type=int, default=None, help="Override MAE hidden dim.")
    parser.add_argument("--mae_num_layers", type=int, default=None, help="Override MAE num layers.")
    parser.add_argument("--mae_num_heads", type=int, default=None, help="Override MAE num heads.")
    parser.add_argument("--mae_dropout", type=float, default=None, help="Override MAE dropout.")
    parser.add_argument("--save_dir", type=str, default="checkpoints/chunk_mae_distill")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--save_best", action="store_true", default=True)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["none", "cosine", "step"],
        help="Learning-rate decay strategy.",
    )
    parser.add_argument("--lr_min", type=float, default=5e-6, help="Minimum lr for cosine schedule.")
    parser.add_argument("--step_size", type=int, default=50, help="StepLR step size (epochs).")
    parser.add_argument("--gamma", type=float, default=0.5, help="StepLR gamma.")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--ddp_find_unused", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_dim", type=int, default=768)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--mae_latent_dim", type=int, default=768)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_inds", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mask_ratio", type=float, default=0.0, help="Fraction of chunks dropped per sample (train only).")
    parser.add_argument("--min_chunks", type=int, default=32, help="Minimum chunks to keep after masking.")
    parser.add_argument("--temperature", type=float, default=0.07, help="InfoNCE temperature.")
    parser.add_argument("--mse_weight", type=float, default=0.5, help="Weight for MSE anchor in alignment loss.")
    parser.add_argument("--rnc_weight", type=float, default=0.5, help="Weight for InfoNCE (rnc) term.")
    parser.add_argument("--cosine_weight", type=float, default=1.0, help="Weight for cosine embedding term.")

    args = parser.parse_args()
    defaults = {action.dest: action.default for action in parser._actions if action.dest != "help"}
    if args.config:
        cfg = _load_config(args.config)
        _apply_config(args, cfg, defaults)

    if not args.chunk_dir:
        raise ValueError("chunk_dir is required (set via --chunk_dir or config).")
    # auto-resolve paths from tree_dir if provided
    if args.tree_dir:
        base = Path(args.tree_dir)
        args.feature_path = args.feature_path or str(base / "count_matrix.tsv")
        args.bin_edges_path = args.bin_edges_path or str(base / "quantile_bin_edges.npy")
        args.newick_path = args.newick_path or str(base / "newick.txt")
        args.otu_csv = args.otu_csv or str(base / "otu.csv")
        feat_json = base / "feature_names.json"
        if args.feature_names is None and feat_json.exists():
            args.feature_names = str(feat_json)

    if not (args.feature_path and args.bin_edges_path and args.mae_ckpt):
        msg = (
            "feature_path, bin_edges_path, and mae_ckpt are required for online teacher.\n"
            f"  tree_dir: {args.tree_dir}\n"
            f"  feature_path: {args.feature_path}\n"
            f"  bin_edges_path: {args.bin_edges_path}\n"
            f"  mae_ckpt: {args.mae_ckpt}"
        )
        raise ValueError(msg)
    return args


def _setup_distributed() -> Tuple[bool, int, int, int]:
    is_distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ["RANK"]) if is_distributed else 0
    world_size = int(os.environ["WORLD_SIZE"]) if is_distributed else 1
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if is_distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return is_distributed, rank, world_size, local_rank


def _load_sample_filter(path: Optional[str]) -> Optional[Iterable[str]]:
    if not path:
        return None
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv"}:
        import pandas as pd

        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        col = "sample_id" if "sample_id" in df.columns else df.columns[0]
        return [str(v).strip() for v in df[col].tolist() if str(v).strip()]
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _load_feature_names(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"feature_names not found: {path}")
    import json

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


def _build_mae_encoder(
    num_otus: int,
    num_bins: int,
    mae_cfg: argparse.Namespace,
    device: torch.device,
) -> TaxaAttentionEncoder:
    enc = TaxaAttentionEncoder(
        num_otus=num_otus,
        hidden_dim=mae_cfg.mae_hidden_dim or 512,
        num_layers=mae_cfg.mae_num_layers or 6,
        num_heads=mae_cfg.mae_num_heads or 8,
        num_bins=num_bins,
        dropout_rate=mae_cfg.mae_dropout if mae_cfg.mae_dropout is not None else 0.05,
    )
    ckpt = torch.load(mae_cfg.mae_ckpt, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    clean = {}
    for k, v in state.items():
        name = k
        for pref in ("module.", "model.", "encoder."):
            if name.startswith(pref):
                name = name[len(pref) :]
        if name.startswith("decoder."):
            continue
        clean[name] = v
    msg = enc.load_state_dict(clean, strict=False)
    total_loaded = len(clean) - len(msg.unexpected_keys)
    print(f"[Teacher] Loaded MAE encoder from {mae_cfg.mae_ckpt} | loaded params: {total_loaded}")
    if msg.missing_keys:
        print(f"[Teacher] missing_keys: {msg.missing_keys[:5]}{'...' if len(msg.missing_keys) > 5 else ''}")
    if msg.unexpected_keys:
        print(f"[Teacher] unexpected_keys: {msg.unexpected_keys[:5]}{'...' if len(msg.unexpected_keys) > 5 else ''}")
    enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def _set_seed(seed: int, rank: int) -> None:
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)


def _maybe_squeeze_teacher(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 3 and t.size(1) == 1:
        return t.squeeze(1)
    return t


def _load_checkpoint(
    path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scaler: GradScaler, is_distributed: bool
) -> Tuple[int, float]:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    epoch = ckpt.get("epoch", 0)
    best_loss = ckpt.get("best_loss", float("inf"))
    if is_distributed:
        model.module.to(next(model.parameters()).device)
    return epoch, best_loss


def _build_teacher_latent_fn_online(encoder: TaxaAttentionEncoder, device: torch.device):
    def _fn(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "mae_tokens" not in batch:
            raise KeyError("Batch missing mae_tokens for online MAE teacher.")
        tokens = batch["mae_tokens"].to(device, non_blocking=True)
        with torch.no_grad():
            latent = encoder(tokens, mode="feat")  # CLS feature
        return latent

    return _fn


def main() -> None:
    args = _parse_args()
    is_distributed, rank, world_size, local_rank = _setup_distributed()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    _set_seed(args.seed, rank)

    if rank == 0:
        print("==== Train MAE chunk distillation ====")
        print(f"chunk_dir:    {args.chunk_dir}")
        print(f"save_dir:     {args.save_dir}")
        print(f"world_size:   {world_size}")

    base_filter = _load_sample_filter(args.sample_filter)
    train_ids = _load_sample_filter(args.train_meta)
    val_ids = _load_sample_filter(args.val_meta)

    def _merge_ids(ids: Optional[Iterable[str]], allow: Optional[Iterable[str]]) -> Optional[List[str]]:
        if ids is None and allow is None:
            return None
        if ids is None:
            return list(allow) if allow is not None else None
        if allow is None:
            return list(ids)
        allow_set = set(allow)
        return [sid for sid in ids if sid in allow_set]

    train_filter = _merge_ids(train_ids, base_filter)
    val_filter = _merge_ids(val_ids, base_filter)

    ds_kwargs = dict(
        data_dir=args.chunk_dir,
        file_ext=args.file_ext,
        feature_path=args.feature_path,
        bin_edges_path=args.bin_edges_path,
        newick_path=args.newick_path,
        otu_csv=args.otu_csv,
        feature_names=args.feature_names,
    )
    train_dataset = PrecomputedChunkDataset(
        **ds_kwargs,
        sample_filter=train_filter,
        mode="random",
        mask_ratio=args.mask_ratio,
        min_chunks=args.min_chunks,
    )
    val_dataset = (
        PrecomputedChunkDataset(
            **ds_kwargs,
            sample_filter=val_filter,
            mode="random",
            mask_ratio=0.0,
            min_chunks=args.min_chunks,
        )
        if val_filter is not None
        else None
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=PrecomputedChunkDataset.collate_fn,
    )

    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if is_distributed else None
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            collate_fn=PrecomputedChunkDataset.collate_fn,
        )
    elif rank == 0:
        print("[Warn] No validation set provided; will track train loss only.")

    if not args.mae_ckpt:
        raise ValueError("Online teacher requires mae_ckpt.")
    if not train_dataset.mae_tokens:
        raise ValueError("Dataset did not produce mae_tokens; check feature_path/bin_edges_path.")

    example_sid = next(iter(train_dataset.mae_tokens))
    num_otus = train_dataset.mae_tokens[example_sid].numel()
    bin_edges = train_dataset.bin_edges if train_dataset.bin_edges is not None else np.load(args.bin_edges_path)
    num_bins = (bin_edges.shape[-1] - 1) if bin_edges.ndim >= 1 else None

    mae_encoder = _build_mae_encoder(
        num_otus=num_otus,
        num_bins=num_bins,
        mae_cfg=args,
        device=device,
    )
    teacher_latent_fn = _build_teacher_latent_fn_online(mae_encoder, device)
    if rank == 0:
        print(f"[Teacher] Online MAE ready | num_otus={num_otus} | num_bins={num_bins}")

    model = ChunkAggregator(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        mae_latent_dim=args.mae_latent_dim,
        num_heads=args.num_heads,
        num_inds=args.num_inds,
        dropout=args.dropout,
    ).to(device)

    if is_distributed:
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=args.ddp_find_unused,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr_min
        )
    elif args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma
        )
    else:
        scheduler = None

    criterion = XMetaAlignmentLoss(
        temperature=args.temperature,
        mse_weight=args.mse_weight,
        rnc_weight=args.rnc_weight,
        cosine_weight=args.cosine_weight,
    ).to(device)

    start_epoch = 0
    best_loss = float("inf")
    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            start_epoch, best_loss = _load_checkpoint(ckpt_path, model, optimizer, scaler, is_distributed)
            if rank == 0:
                print(f"[Resume] Loaded checkpoint from epoch {start_epoch} | best_loss {best_loss:.4f}")
        else:
            if rank == 0:
                print(f"[Warn] Resume checkpoint not found at {ckpt_path}")

    trainer = ChunkDistillationTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scaler=scaler,
        teacher_latent_fn=teacher_latent_fn,
        save_dir=save_dir,
        rank=rank,
        world_size=world_size,
        amp=args.amp,
        grad_clip=args.grad_clip,
        log_interval=args.log_interval,
        save_every=args.save_every,
        save_best=args.save_best,
        best_loss=best_loss,
        scheduler=scheduler,
    )
    trainer.fit(train_loader, val_loader, epochs=args.epochs, start_epoch=start_epoch)

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
