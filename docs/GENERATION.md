# Conditional profile generation

This entrypoint completes explicitly supplied partial profiles. It contains the
DDIM sampling and decoding code, without experiment-specific sample selection,
labels, metrics, or figure scripts. You must supply a complete DiT checkpoint,
the matching MAE checkpoint and bins, and the corresponding model configuration.
This repository does not include pretrained weights or claim reproduction of
any reported experiment.

## Command

From the repository root, after preparing matching local files:

```bash
python -m gutclip.cmdline.sample_xmeta_dit \
  --config configs/examples/dit.yaml \
  --ckpt checkpoints/dit.pt \
  --input data/generation_input.npz \
  --output outputs/generated.npz \
  --abundance-scale 1 \
  --num-steps 50 --batch-size 8 --device cuda --seed 42
```

The example configuration describes a new training chain. Replace it with the
configuration matching your checkpoints. Input/output paths are relative to your
working directory. Existing output files are not overwritten. Use `--device cpu`
for CPU execution; full-size models can require substantial memory and time.

`--abundance-scale` is required: use **1** if the MAE was trained on proportions,
**100** if it was trained on percentages, or the recorded conversion appropriate
to its bins. The NPZ input and output always use proportions. Only the encoder
input is multiplied by this value; decoded abundances are converted back before
closure. Never change the multiplier to guess a checkpoint's training units.
This is different from `latent_diffusion.scale_factor`, which rescales latent
vectors inside the diffusion model and must also match training.

## Input NPZ

Save arrays with `numpy.savez` or `numpy.savez_compressed`. The loader uses
`allow_pickle=False`; no object arrays or Python dictionaries are needed.

| Array | Shape / type | Meaning |
| --- | --- | --- |
| `known_abundance` | `[B, N]`, numeric | Observed relative abundances, nonnegative and finite; observed row mass at most 1. Values at missing positions are ignored; use 0 there. |
| `mask_missing` | `[B, N]`, boolean | `True` means predict this taxon, `False` means preserve its observation. An observed zero is therefore different from a missing value. |
| `dna` | `[B, L, D]`, float | Padded per-sample sequence chunk embeddings. `D` must equal `model.student.input_dim`. |
| `dna_pad_mask` | `[B, L]`, boolean | `True` indicates padded chunks; every sample must have at least one real chunk when DNA conditioning is enabled. |
| `meta_ids` | `[B, F]`, integer | Already encoded metadata IDs in the exact training field order and category vocabulary. Required when metadata embeddings are configured and enabled. |

Here `B` is the sample count, `N` the taxon count, `L` the padded chunk count,
`D` the embedding dimension, and `F` the number of metadata fields. Taxon order
must match the MAE feature order. The NPZ does not infer or reorder taxa or
metadata categories. Keep its row IDs and ordered taxon names alongside the
bundle in your own data records.

A preparation pattern using your own aligned arrays is:

```python
np.savez_compressed(
    "data/generation_input.npz",
    known_abundance=known_proportions,  # [B, N]
    mask_missing=missing_mask,         # [B, N]
    dna=padded_dna_chunks,             # [B, L, D]
    dna_pad_mask=chunk_padding,        # [B, L]
    meta_ids=encoded_metadata,         # [B, F], omit if not configured
)
```

Use the training vocabulary to obtain `meta_ids`; assigning fresh category IDs
from an inference table can change their meanings even if all IDs are in range.
DNA arrays may be omitted only when the supplied training configuration explicitly
disables DNA conditioning (`ablation.enable: true`, `ablation.use_dna: false`).
The name of this existing condition-switch field is retained for compatibility;
this release includes no ablation experiment runner. Do not turn off a condition
merely to bypass missing inputs for a model trained to use it.

## Model and output behavior

- Prediction type is read from `train.prediction_type`, falling back to the
  top-level `prediction_type`, then `sample`. Supported values are `sample`,
  `x0` (the same target), and `eps`.
- The sampler uses deterministic DDIM updates, the existing latent clamp
  `[-6 * scale_factor, 6 * scale_factor]`, and soft expectation over MAE bin
  centers. The generation tokenizer retains its existing zero threshold of
  `1e-9` in MAE abundance units and left-closed bin assignment.
- Both checkpoints must contain complete compatible state dictionaries, either
  directly or under `model` / `state_dict`. Leading `module.` and `model.`
  prefixes are accepted. Missing or mismatched weights stop generation; no
  partially initialized model is silently used. Checkpoints are loaded as
  training objects, so use files from a trusted source.
- A complete DiT state includes its frozen student. During generation, the
  standalone `model.student.ckpt` path is not loaded; student architecture and
  attention head count must still match the DiT's training configuration.
  Attention head count cannot be verified from weight shapes alone.
- Output `abundance` has shape `[B, N]` in input row/taxon order. Observed values
  remain exactly those supplied after conversion to float64. Missing values
  receive the remaining mass in proportion to their nonnegative predictions.
  Fully missing rows are normalized to total mass 1; fully observed rows must
  already be closed. Float32 rounding within `1e-6` is tolerated.
- Infeasible closure, such as observed mass above 1 or zero missing predicted
  mass with positive residual mass, raises an error. The code does not replace
  these cases with invented uniform abundances.

The output NPZ contains `abundance`, `mask_missing`, and `seed`. Reuse the same
seed, batch size, configuration, checkpoints, and software environment when
comparing runs; changing the batch size can change random number allocation.

## Lightweight verification

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest --noconftest -q tests/test_generation.py
```

These tests use temporary miniature models and input arrays. They check sampler
prediction types, checkpoint completeness, input validation, explicit unit
conversion, and observation-preserving closure. They are not scientific
performance measurements and do not use or alter real checkpoints.
