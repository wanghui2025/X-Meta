#!/usr/bin/env python3
import os
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import OmegaConf

from gutclip.data.tree_diffusion_dataset import TreeDiffusionDataModule
from gutclip.diffusion import linear_beta_schedule, cosine_beta_schedule
from gutclip.engine.trainer_tree_diffusion import TreeDiffusionTrainer
from gutclip.models import build_model
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE


def is_dist():
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_ddp(args_device: str):
    if is_dist():
        os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
        dist.init_process_group(backend="nccl", init_method="env://")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        device = torch.device(args_device)
    return rank, world_size, local_rank, device


def _load_mae_encoder(cfg, num_otus: int, device: torch.device):
    ldm_cfg = cfg.get("latent_diffusion", {})
    if not ldm_cfg or not ldm_cfg.get("enable", False):
        return None, None, 1.0

    ckpt_path = ldm_cfg.get("mae_ckpt", None)
    bin_edges_path = ldm_cfg.get("bin_edges_path", None)
    if not bin_edges_path:
        # fallback: allow reading from data block for backward compatibility
        bin_edges_path = cfg.get("data", {}).get("bin_edges_path")
    if not ckpt_path:
        raise ValueError("latent_diffusion.mae_ckpt is required when LDM is enabled.")
    if not bin_edges_path:
        raise ValueError("latent_diffusion.bin_edges_path (or data.bin_edges_path) is required when LDM is enabled.")

    bin_edges = np.load(bin_edges_path)
    num_bins = max(1, len(bin_edges) - 1)

    enc_cfg = ldm_cfg.get("encoder", {})
    encoder = TaxaAttentionEncoder(
        num_otus=num_otus,
        hidden_dim=enc_cfg.get("hidden_dim", 256),
        num_layers=enc_cfg.get("num_layers", 4),
        num_heads=enc_cfg.get("num_heads", 4),
        num_bins=enc_cfg.get("num_bins", num_bins),
        dropout_rate=enc_cfg.get("dropout", enc_cfg.get("dropout_rate", 0.2)),
    )
    mae_model = XMetaMAE(encoder, mask_ratio=ldm_cfg.get("mask_ratio", 0.0))

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
    clean_state = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            k = k[len("model."):]
        if k.startswith("module."):
            k = k[len("module."):]
        clean_state[k] = v
    missing, unexpected = mae_model.load_state_dict(clean_state, strict=False)
    print(f"[MAE] Loading encoder/decoder from {ckpt_path}")
    print(f"[MAE] Keys in ckpt={len(clean_state)} | missing={len(missing)} | unexpected={len(unexpected)}")
    if missing:
        print(f"[MAE] first missing: {missing[:10]}")
    if unexpected:
        print(f"[MAE] first unexpected: {unexpected[:10]}")
    missing_decoder = [k for k in missing if k.startswith("decoder.")]
    if missing_decoder:
        print(f"[MAE] WARN: decoder weights missing ({len(missing_decoder)}) e.g. {missing_decoder[:5]}")

    mae_model = mae_model.to(device).eval()
    for p in mae_model.parameters():
        p.requires_grad_(False)

    scale_factor = float(ldm_cfg.get("scale_factor", 1.0))
    return mae_model.encoder, mae_model.decoder, torch.from_numpy(bin_edges).float(), scale_factor


def main():
    parser = argparse.ArgumentParser(description="Train XMetaDiT")
    parser.add_argument("--config", type=str, default="configs/examples/dit.yaml", help="Config file path")
    parser.add_argument("--device", type=str, default="cuda", help="Device for single GPU")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--resume",
        type=str,
        nargs="?",
        const="auto",
        default=None,
        help="Resume training. Pass a path or use --resume (auto) to load output_dir/latest.pt if it exists.",
    )
    args = parser.parse_args()

    rank, world, local_rank, device = setup_ddp(args.device)
    is_main = (rank == 0)

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    cfg = OmegaConf.load(args.config)
    ckpt_dir = Path(cfg.get("output_dir", "checkpoints/tree_diffusion"))
    if is_main:
        print(f"[INFO] DDP world={world}, rank={rank}, local_rank={local_rank}")
        print(f"[INFO] Device: {device}")
        print(f"[INFO] Config: {cfg}")

    data_module = TreeDiffusionDataModule(cfg)
    data_module.setup()
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    if is_main:
        print(f"[INFO] Train size: {len(train_loader.dataset)}")
        print(f"[INFO] Val size: {len(val_loader.dataset)}")

    mae_encoder = None
    mae_decoder = None
    mae_bin_edges = None
    mae_scale = 1.0
    ldm_cfg = cfg.get("latent_diffusion", {})
    if ldm_cfg and ldm_cfg.get("enable", False):
        sample = data_module.train_set[0]
        if not hasattr(sample, "otu_abundance") or sample.otu_abundance is None:
            raise ValueError("Latent diffusion requires per-taxon abundances in the input dataset.")
        num_otus = int(sample.otu_abundance.numel())
        mae_encoder, mae_decoder, mae_bin_edges, mae_scale = _load_mae_encoder(cfg, num_otus, device)
        if is_main:
            print(f"[INFO] LDM enabled | num_otus={num_otus} scale={mae_scale}")

    model = build_model(cfg)
    model.to(device)
    if is_dist():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    T = cfg.T
    if cfg.get("beta_schedule", "linear") == "cosine":
        betas = cosine_beta_schedule(T)
    else:
        betas = linear_beta_schedule(T, cfg.get("beta_start", 1e-4), cfg.get("beta_end", 0.02))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    trainer = TreeDiffusionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=cfg.train.epochs,
        betas=betas,
        cfg=cfg,
        mae_encoder=mae_encoder,
        mae_decoder=mae_decoder,
        mae_bin_edges=mae_bin_edges,
        mae_scale_factor=mae_scale,
        device=device,
    )

    # optional resume
    resume_path = None
    if args.resume:
        if args.resume == "auto":
            candidate = ckpt_dir / "latest.pt"
            if candidate.exists():
                resume_path = candidate
            elif is_main:
                print(f"[WARN] 自动续训未找到检查点: {candidate}")
        else:
            resume_path = Path(args.resume)
            if not resume_path.exists():
                if is_main:
                    print(f"[WARN] 指定的续训检查点不存在: {resume_path}, 将从头开始。")
                resume_path = None

    if is_main:
        print("[INFO] Start training...")
    start_epoch = 0
    if resume_path is not None:
        start_epoch = trainer.load_checkpoint(resume_path)
    trainer.fit(start_epoch=start_epoch)
    if is_main:
        print("[INFO] Training finished.")

    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
