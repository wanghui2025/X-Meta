# Small CPU smoke example

From the repository root, after installing the package and its dependencies:

```bash
python examples/smoke_test.py
```

This example creates two invented samples with four taxa and short random DNA
embedding tensors. It runs tiny, untrained MAE, sequence aggregation and DiT
models on CPU, checks output shapes and finite losses, and passes the DiT output
through the MAE decoder. It does not read data or weights, access the network,
write checkpoints or perform training. Printed losses are diagnostic values;
they are not experimental results. DiT's final layer starts at zero, so its
initial output is expected to be zero; a passing smoke check is not evidence
of useful generated profiles.

The smoke model dimensions and masking rate are deliberately small and differ
from the training examples. Its DiT loss is a simple diagnostic latent MSE;
full training also uses positional weights and optional abundance-state loss.
It does not run the diffusion sampling loop or validate a trained checkpoint.

## Training with your own prepared inputs

The three YAML files under `configs/examples/` are editable templates for new
training. They do not include actual data or weights and are not paper-run
configurations. See [input formats](../docs/INPUT_FORMATS.md) before using them.
Run from the repository root:

```bash
python pretrain_foundation.py --config configs/examples/pretrain.yaml
python -m gutclip.cmdline.train_mae_chunk_distill --config configs/examples/align.yaml
python -m gutclip.cmdline.train_xmeta_dit --config configs/examples/dit.yaml --seed 42
```

Complete MAE training first, then update `teacher_model.mae_ckpt` in the
alignment config and `latent_diffusion.mae_ckpt` in the DiT config to that same
selected checkpoint. Complete alignment, then update `model.student.ckpt` in
the DiT config. Reuse the same bins and taxon order throughout. The placeholder
paths `checkpoints/mae.pt` and `checkpoints/student.pt` are not generated
automatically. Actual training is substantially more demanding than this smoke
example and is expected to use your own data and suitable hardware.

See [generation](../docs/GENERATION.md) for running a trained generator. No
pretrained weights, paper data, evaluation results or plotted figures are
included in this source branch.
