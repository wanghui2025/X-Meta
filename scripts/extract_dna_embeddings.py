#!/usr/bin/env python
"""
Extract sample-level DNA embeddings from precomputed chunk tensors using a trained ChunkAggregator.
Outputs a compressed .npz with:
  - embeddings : (N, D)
  - sample_ids : (N,)

Design choices (aligned with training):
  - input_dim=768, hidden_dim=512, mae_latent_dim=512, num_heads=8, num_inds=64
    (must match the configuration used to train the supplied checkpoint)
  - padding value = 0.0; pad_mask True = padding
  - deterministic front truncation when length > max_chunks
  - optional min_chunks filter
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple,Optional

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# Direct script execution puts scripts/xmeta.py ahead of the package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xmeta.models.chunk_aggregator import ChunkAggregator


class DNAInferenceDataset(Dataset):
    def __init__(
        self,
        meta_path: str,
        data_dir: str,
        max_chunks: Optional[int],
        min_chunks: int,
    ):
        self.data_dir = Path(data_dir)
        self.max_chunks = max_chunks
        self.min_chunks = min_chunks

        df = (pd.read_csv(meta_path) if meta_path else
              pd.DataFrame({"sample_id": [p.stem for p in sorted(self.data_dir.glob("*.pt"))]}))
        if "sample_id" not in df.columns:
            raise ValueError("CSV must contain column 'sample_id'.")
        self.samples: List[Tuple[str, Path]] = []

        for _, row in df.iterrows():
            sid = str(row["sample_id"])
            path = self.data_dir / f"{sid}.pt"
            if not path.exists():
                continue
            self.samples.append((sid, path))

        print(f"[scan] valid files: {len(self.samples)}/{len(df)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sid, path = self.samples[idx]
        obj = torch.load(path, map_location="cpu")
        tensor = obj.get("chunk") if isinstance(obj, dict) and "chunk" in obj else obj
        if tensor.dim() != 2:
            raise ValueError(f"Expect 2D chunk tensor, got {tuple(tensor.shape)} at {path}")

        if self.min_chunks and tensor.size(0) < self.min_chunks:
            return None
        if self.max_chunks and tensor.size(0) > self.max_chunks:
            tensor = tensor[: self.max_chunks]

        return tensor.float(), sid


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    tensors, sids = zip(*batch)
    padded = pad_sequence(tensors, batch_first=True, padding_value=0.0)
    lengths = torch.tensor([t.size(0) for t in tensors])
    max_len = padded.size(1)
    pad_mask = torch.arange(max_len).expand(len(tensors), max_len) >= lengths.unsqueeze(1)
    return padded, pad_mask, list(sids)


def load_model(ckpt_path: Path, args, device: torch.device):
    model = ChunkAggregator(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        mae_latent_dim=args.mae_latent_dim,
        num_heads=args.num_heads,
        num_inds=args.num_inds,
        dropout=args.dropout,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model = model.float().to(device)
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Extract DNA embeddings with ChunkAggregator.")
    p.add_argument("--meta", default=None, help="CSV with sample_id (optional if --data-dir only)")
    p.add_argument("--data-dir", required=True, help="Directory containing <sample_id>.pt chunk tensors")
    p.add_argument("--out", required=True, help="Output npz path")
    p.add_argument("--ckpt", required=True, help="Path to chunk distill checkpoint")
    # Model dimensions must match the supplied checkpoint, including head count.
    p.add_argument("--input-dim", type=int, default=768)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--mae-latent-dim", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-inds", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0, help="kept 0 for inference")
    # runtime
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-chunks", type=int, default=None, help="Deterministic front truncation; None = no truncation")
    p.add_argument("--min-chunks", type=int, default=0, help="Skip samples shorter than this; 0 = no filter")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.meta:
        dataset = DNAInferenceDataset(
            meta_path=args.meta,
            data_dir=args.data_dir,
            max_chunks=args.max_chunks,
            min_chunks=args.min_chunks,
        )
    else:
        # No metadata file: enumerate chunk tensors without a shared temp file.
        dataset = DNAInferenceDataset(
            meta_path=None,
            data_dir=args.data_dir,
            max_chunks=args.max_chunks,
            min_chunks=args.min_chunks,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    model = load_model(Path(args.ckpt), args, device)

    embs, sids = [], []
    with torch.no_grad():
        for packed in tqdm(loader, desc="Extract"):
            if packed is None:
                continue
            batch, pad_mask, sid = packed
            batch = batch.to(device)
            pad_mask = pad_mask.to(device)
            out = model(batch, mask=pad_mask)
            embs.append(out.cpu().numpy())
            sids.extend(sid)

    if len(embs) == 0:
        print("[warn] no embeddings extracted.")
        return

    embs = np.concatenate(embs, axis=0)
    sids = np.array(sids)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, embeddings=embs, sample_ids=sids)
    print(f"[done] saved {embs.shape} to {args.out}")


if __name__ == "__main__":
    main()
