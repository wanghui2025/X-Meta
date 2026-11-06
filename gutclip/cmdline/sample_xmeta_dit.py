"""Generate/complement abundance profiles from an explicit NPZ input bundle."""
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from gutclip.generation import generate_profiles


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Matching DiT training configuration")
    parser.add_argument("--ckpt", required=True, type=Path, help="Complete trusted DiT checkpoint")
    parser.add_argument("--input", required=True, type=Path, help="NPZ bundle; see docs/GENERATION.md")
    parser.add_argument("--output", required=True, type=Path, help="Output NPZ (must not already exist)")
    parser.add_argument("--abundance-scale", required=True, type=float,
                        help="Relative-abundance to MAE-unit multiplier: e.g. 1 for proportions, 100 for percentages")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    cfg = OmegaConf.load(args.config)
    with np.load(args.input, allow_pickle=False) as bundle:
        required = {"known_abundance", "mask_missing"}
        if not required.issubset(bundle.files):
            raise ValueError(f"Input NPZ requires {sorted(required)}")
        known, mask = bundle["known_abundance"], bundle["mask_missing"]
        optional = {key: bundle[key] if key in bundle.files else None
                    for key in ("dna", "dna_pad_mask", "meta_ids")}
    torch.manual_seed(args.seed)
    abundance = generate_profiles(
        cfg, args.ckpt, known, mask, abundance_scale=args.abundance_scale, device=args.device,
        num_steps=args.num_steps, batch_size=args.batch_size, **optional,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, abundance=abundance, mask_missing=mask.astype(bool), seed=args.seed)
    print(f"Saved {len(abundance)} generated profiles to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
