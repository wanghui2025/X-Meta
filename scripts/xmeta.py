#!/usr/bin/env python3
"""Launch the core workflows from a source checkout using the active Python."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "pretrain": ("pretrain_foundation.py",),
    "align": ("-m", "gutclip.cmdline.train_mae_chunk_distill"),
    "train-generator": ("-m", "gutclip.cmdline.train_xmeta_dit"),
    "generate": ("-m", "gutclip.cmdline.sample_xmeta_dit"),
    "bin": ("scripts/compute_edges.py",),
    "extract-abundance": ("scripts/extract_xmeta_embeddings.py",),
    "extract-sequence": ("scripts/extract_dna_embeddings.py",),
    "prepare-dna": ("-m", "gutclip.utils.extract_dnabert_embeddings"),
    "smoke": ("examples/smoke_test.py",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("task", choices=["list", *TASKS])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.task == "list":
        if args.arguments:
            parser.error("list takes no arguments")
        for name, target in TASKS.items():
            print(f"{name:20s} {' '.join(target)}")
        return 0
    forwarded = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    command = [sys.executable, *TASKS[args.task], *forwarded]
    if args.dry_run:
        print(f"cd {shlex.quote(str(ROOT))} && {shlex.join(command)}")
        return 0
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
