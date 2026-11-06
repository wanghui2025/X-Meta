import argparse
import math
import os
import shutil
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from gutclip.data.unlabeled_dataset import XMetaBinningDataset
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE


def _load_otu_list(path: str):
    df = pd.read_csv(path, header=None)
    if df.shape[0] == 1:
        return df.iloc[0].astype(str).tolist()
    if df.shape[1] == 1:
        return df.iloc[:, 0].astype(str).tolist()
    return df.astype(str).iloc[0].tolist()


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cfg_get(cfg: Dict, keys: Tuple[str, ...], default=None):
    cur = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _coerce_value(value, default):
    if default is None:
        return value
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        if value is None:
            return value
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(default, str):
        return str(value)
    return value


def _apply_config(args: argparse.Namespace, cfg: Dict, defaults: Dict[str, object]) -> None:
    mapping = {
        ("data", "feature_path"): "feature_path",
        ("data", "otu_csv"): "otu_csv",
        ("data", "newick_path"): "newick_path",
        ("train", "save_dir"): "save_dir",
        ("train", "epochs"): "epochs",
        ("train", "batch_size"): "batch_size",
        ("train", "num_workers"): "num_workers",
        ("train", "pin_memory"): "pin_memory",
        ("train", "lr"): "lr",
        ("train", "weight_decay"): "weight_decay",
        ("train", "mask_ratio"): "mask_ratio",
        ("train", "mask_zero_ratio"): "mask_zero_ratio",
        ("train", "log_interval"): "log_interval",
        ("train", "preview_k"): "preview_k",
        ("train", "save_every"): "save_every",
        ("train", "save_best"): "save_best",
        ("train", "save_stats"): "save_stats",
        ("train", "warmup_epochs"): "warmup_epochs",
        ("train", "warmup_steps"): "warmup_steps",
        ("train", "min_lr"): "min_lr",
        ("train", "ddp_find_unused"): "ddp_find_unused",
        ("train", "seed"): "seed",
        ("data", "bin_edges_path"): "bin_edges_path",
        ("model", "hidden_dim"): "hidden_dim",
        ("model", "num_layers"): "num_layers",
        ("model", "num_heads"): "num_heads",
        ("model", "dropout"): "dropout",
    }
    for keys, arg_name in mapping.items():
        val = _cfg_get(cfg, keys)
        if val is None:
            continue
        if getattr(args, arg_name) == defaults.get(arg_name):
            default_val = defaults.get(arg_name)
            setattr(args, arg_name, _coerce_value(val, default_val))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain XMetaMAE on unlabeled features")
    parser.add_argument("--config", type=str, default="configs/examples/pretrain.yaml", help="Path to YAML config")
    parser.add_argument("--feature_path", type=str, default=None, help="Path to count matrix (csv/tsv/parquet)")
    parser.add_argument("--otu_csv", type=str, default=None, help="Optional OTU list for column alignment")
    parser.add_argument("--save_dir", type=str, default="checkpoints/foundation_v1")
    parser.add_argument("--newick_path", type=str, default=None, help="Optional newick tree for feature order")
    parser.add_argument("--bin_edges_path", type=str, default=None, help="Path to quantile bin edges .npy")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--mask_ratio", type=float, default=0.30)
    parser.add_argument("--mask_zero_ratio", type=float, default=None,
                        help="Zero-state masking probability (default: 0.0; overrides YAML).")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--preview_k", type=int, default=5)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--save_best", action="store_true", default=True)
    parser.add_argument("--no_save_best", dest="save_best", action="store_false")
    parser.add_argument("--save_stats", action="store_true", help="Save bin edges to save_dir")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--ddp_find_unused", action="store_true", default=True)
    parser.add_argument("--no_ddp_find_unused", dest="ddp_find_unused", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume (expects model/optimizer/scheduler/best_loss)")
    args = parser.parse_args()
    defaults = {action.dest: action.default for action in parser._actions if action.dest != "help"}
    if args.config:
        cfg = _load_config(args.config)
        _apply_config(args, cfg, defaults)
    args.mask_zero_ratio = 0.0 if args.mask_zero_ratio is None else float(args.mask_zero_ratio)
    if not 0.0 <= args.mask_zero_ratio <= 1.0:
        parser.error("--mask_zero_ratio must be between 0 and 1")
    if not args.feature_path:
        raise ValueError("feature_path is required (set via --feature_path or config).")
    if not args.bin_edges_path:
        raise ValueError("bin_edges_path is required (set via --bin_edges_path or config).")
    return args


def _print_preview(x, pred, mask, k: int):
    if k <= 0:
        return
    masked_idx = torch.nonzero(mask[0], as_tuple=False).flatten()[:k]
    if masked_idx.numel() == 0:
        return
    real_vals = x[0, masked_idx].detach().cpu().numpy().astype(int)
    pred_vals = pred[0, masked_idx].detach().cpu().numpy().astype(int)
    print(f"    real: {real_vals}")
    print(f"    pred: {pred_vals}")


def main() -> None:
    args = _parse_args()
    is_distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = 0
    world_size = 1
    local_rank = 0
    if is_distributed:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    otu_list = None
    if args.otu_csv:
        otu_list = _load_otu_list(args.otu_csv)

    dataset = XMetaBinningDataset(
        args.feature_path,
        bin_edges_path=args.bin_edges_path,
        tree_features_list=otu_list,
        newick_path=args.newick_path,
    )
    sampler = None
    if is_distributed:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )

    num_otus = dataset.data.shape[1]
    encoder = TaxaAttentionEncoder(
        num_otus=num_otus,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_bins=getattr(dataset, "num_bins", 100),
        dropout_rate=args.dropout,
    )
    model = XMetaMAE(encoder, mask_ratio=args.mask_ratio, mask_zero_ratio=args.mask_zero_ratio)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=args.ddp_find_unused,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else max(0, args.warmup_epochs * len(loader))
    min_lr_ratio = max(0.0, min(args.min_lr / args.lr, 1.0))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        if total_steps <= warmup_steps:
            return min_lr_ratio
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))

        # 只加载模型权重，优化器/调度器/epoch 全部重新开始（重新warmup）
        raw_model = model.module if hasattr(model, "module") else model

        # 兼容 state_dict 是否包含 "module." 前缀
        needs_strip = any(k.startswith("module.") for k in state.keys())
        if needs_strip:
            state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        msg = raw_model.load_state_dict(state, strict=False)

        if hasattr(raw_model, "mask_ratio"):
            raw_model.mask_ratio = args.mask_ratio
        if not is_distributed or rank == 0:
            print(f"[RESUME] Loaded weights from {args.resume}")
            if hasattr(msg, "missing_keys") and msg.missing_keys:
                print(f"[RESUME] Missing keys: {msg.missing_keys[:5]}{'...' if len(msg.missing_keys) > 5 else ''}")
            print(f"[CONFIG] Force mask_ratio = {args.mask_ratio}")

    if not is_distributed or rank == 0:
        print(f"[CONFIG] mask_ratio={args.mask_ratio}, mask_zero_ratio={args.mask_zero_ratio}")
        print("Start pretraining...")
    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S") if (not is_distributed or rank == 0) else ""
    if is_distributed:
        obj_list = [run_tag]
        dist.broadcast_object_list(obj_list, src=0)
        run_tag = obj_list[0]
    run_dir = os.path.join(args.save_dir, run_tag)
    os.makedirs(run_dir, exist_ok=True)
    if not is_distributed or rank == 0:
        if args.config:
            cfg_name = Path(args.config).name
            shutil.copy2(args.config, os.path.join(run_dir, cfg_name))
    if is_distributed:
        dist.barrier()
    if (not is_distributed or rank == 0) and args.save_stats:
        edges = getattr(dataset, "bin_edges", None)
        if edges is not None:
            np.save(os.path.join(run_dir, "bin_edges.npy"), edges)
            print(f"[OK] Bin edges saved to {os.path.join(run_dir, 'bin_edges.npy')}")
        feature_names = getattr(dataset, "feature_names", None)
        if feature_names is not None:
            feat_path = os.path.join(run_dir, "feature_names.json")
            with open(feat_path, "w", encoding="utf-8") as f:
                json.dump(feature_names, f, ensure_ascii=False, indent=2)
            print(f"[OK] Feature names saved to {feat_path}")
    best_loss = float("inf")
    best_path = None
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        if sampler is not None:
            sampler.set_epoch(epoch)

        for step, x in enumerate(loader):
            x = x.to(device, non_blocking=True)
            loss, pred, mask = model(x)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            steps += 1

            if (not is_distributed or rank == 0) and args.log_interval > 0 and step % args.log_interval == 0:
                print(
                    f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}] "
                    f"Loss: {loss.item():.4f}"
                )
                _print_preview(x, pred, mask, args.preview_k)

        if is_distributed:
            totals = torch.tensor([total_loss, steps], dtype=torch.float64, device=device)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            avg_loss = (totals[0] / max(1.0, totals[1])).item()
        else:
            avg_loss = total_loss / max(1, len(loader))

        if not is_distributed or rank == 0:
            print(f"Epoch {epoch + 1} avg loss: {avg_loss:.4f}")

        if (not is_distributed or rank == 0) and args.save_best and avg_loss < best_loss:
            if best_path and os.path.exists(best_path):
                try:
                    os.remove(best_path)
                except OSError:
                    pass
            best_loss = avg_loss
            mae_full = model.module if is_distributed else model  # includes decoder
            best_path = os.path.join(
                run_dir,
                f"fm_mae_full_best_{run_tag}_loss{best_loss:.4f}.pth",
            )
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": mae_full.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "config": vars(args),
                },
                best_path,
            )
            print(f"[OK] New best saved: {best_path} (encoder+decoder)")

        if (not is_distributed or rank == 0) and args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            save_full_path = os.path.join(run_dir, f"fm_mae_full_ep{epoch + 1}.pth")
            mae_full = model.module if is_distributed else model
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": mae_full.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "config": vars(args),
                },
                save_full_path,
            )

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
