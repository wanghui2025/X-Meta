# Inputs and checkpoint compatibility

The example configurations are starting points for new training runs. They do
not identify the settings used for any existing paper result. Data, pretrained
weights and run outputs are not distributed in this source branch. All relative
paths in the examples are interpreted from the repository root.

## Abundance matrix and taxon order

`data/abundance.csv` is a numeric samples-by-taxa CSV with an explicit `sample_id`
column. TSV input is also supported when the filename ends in `.tsv` or `.txt`.
Do not include label, batch or other metadata columns among abundance features.
Use non-negative, finite abundances, unique sample IDs and a consistent unit.
A format illustration, not research data:

```csv
sample_id,taxon_a,taxon_b,taxon_c
example_1,0.6,0.4,0.0
example_2,0.0,0.3,0.7
```

`data/otus.csv` contains the matching taxon names, one name per line, without a
header. Retain this exact order across pretraining, alignment and DiT. The loaders
can reorder columns and fill missing named taxa with zero; prepare the correct
column set yourself so that absent columns are not mistaken for measured zeros.
The MAE's `train.save_stats: true` also saves an ordered `feature_names.json`
alongside its training outputs.

Pretraining consumes every row in its input matrix. Prepare a training-only
matrix before pretraining; the script does not perform a train/validation split.
For alignment and DiT, `data/train.csv` and `data/val.csv` select disjoint samples:

```csv
sample_id
example_1
```

Each selected sample must have both an abundance row and a corresponding DNA
embedding file. Avoid relying on filename suffix normalization to distinguish
samples; use the same simple IDs throughout.

## Bins and abundance units

`data/bin_edges.npy` is a one-dimensional, increasing NumPy array of global bin
edges. There are `K = len(bin_edges) - 1` non-zero bins and `K+1` abundance states
including zero. The training tokenizers map values at or below `1e-6` to zero. Positive values use the
implementation's `np.digitize(..., right=False)` convention and clipping to
`1..K` (internal intervals are left-closed and right-open).
The retained generation tokenizer uses `1e-9` instead, as described in
[GENERATION.md](GENERATION.md); this source cleanup does not change that
pre-existing numerical convention.

Prepare edges from training abundances only:

```bash
python scripts/compute_edges.py \
  --count_matrix data/abundance_train.csv \
  --save_path data/bin_edges.npy --num_bins 100
```

The edge builder removes duplicate quantiles, so the actual K may be below the
requested count. Use the generated array to determine K; do not resize or
replace it when loading a trained MAE. Reuse the same file for alignment and
both `data.bin_edges_path` and `latent_diffusion.bin_edges_path` in DiT.

Do not silently switch between fractions (row sum near 1), percentages (near
100), or counts. The example paths imply no unit conversion. A checkpoint must
receive abundances in the unit used to estimate its edges and train its MAE.

## DNA chunk embeddings

`data/dna/<sample_id>.pt` contains one floating-point PyTorch tensor of shape
`[number_of_chunks, input_dim]`, saved with `torch.save(tensor, path)`. Files must
be nonempty and each tensor must contain at least one chunk. The example input
dimension is 768. These are input embeddings, not model checkpoints; neither is
bundled in this branch.

Alignment uses `model.input_dim`; DiT uses `model.student.input_dim`. Both must
match the tensor's last dimension and the sequence encoder used to produce it.
Keep the extraction model, tokenizer/preprocessing, pooling and chunking settings
with your own run records. Changing those settings changes the student input,
even if the tensor dimension stays the same.

The `mae_only` DiT data loader currently reads DNA files even when a DNA condition
is disabled. Disabling a condition alone does not remove its input-file
requirements.

## Structured metadata

The DiT example uses `data/metadata.csv` with a `sample_id` column and the five
configured fields: `age_bin`, `sex`, `country`, `bmi_bin`, `disease`. Supply
already binned categorical values. Represent missing categories explicitly as
`Unknown` rather than empty cells.

The training loader assigns `Unknown` to ID 0 and allocates other category IDs
in first-occurrence order within the supplied table. Consequently:

- Keep the field order in `data.meta_fields` fixed.
- Preserve the training category-to-ID mapping for generation. Merely retaining
  the same number of categories does not preserve this mapping.
- Each corresponding `model.meta_num_classes` value must include the Unknown
  slot and be greater than every ID used in that field.
- The values `[9, 4, 65, 6, 126]` in the example are capacities to adapt, not
  proof that your table has those vocabularies.

Do not rebuild a vocabulary from a small inference-only subset or treat existing
integer category IDs as if they were the original category strings. Missing
metadata files may disable conditioning instead of causing an immediate error;
check your file and vocabulary before launching training.

## Moving between stages

| Artifact | Required agreement |
| --- | --- |
| MAE checkpoint | Taxon count and order, actual K, hidden dimension, layer/head counts, abundance unit |
| Aligned student checkpoint | Input embedding pipeline/dimension, hidden/output dimensions, attention heads and inducing-point count; the MAE teacher identity |
| DiT checkpoint | DiT architecture, MAE decoder and bins, student architecture, metadata field order/vocabulary, latent scale, diffusion schedule and prediction type |

The example MAE has hidden size 512, 6 layers and 8 heads. The example student
uses 8 heads in **both** alignment and DiT. These are a consistent starting
point for new training. A different attention head count can load tensors with
the same shapes but change their meaning; never infer the correct head count
from successful weight loading alone.

After training, select the checkpoints you intend to use and update the example
paths `checkpoints/mae.pt` and `checkpoints/student.pt`. These names are
placeholders, not automatic names or provided downloads. Keep each artifact's
configuration and checksum, the training command, feature order, bins, data
split IDs and metadata mapping with it. The student checkpoint does not by
itself contain all architecture settings needed to reconstruct it.

For DiT, `taxa_dim` must match the MAE hidden size. Preserve
`latent_diffusion.scale_factor`, `T`, beta schedule and
`train.prediction_type` for generation. The example predicts the clean latent
(`sample`), not diffusion noise. Use the generation interface described in
[GENERATION.md](GENERATION.md), with matching checkpoints and prepared inputs.

## Local preparation checklist

1. Prepare disjoint sample lists and training-only abundance data for fitting
   bins and pretraining.
2. Freeze the ordered taxon list, input units and global bin edges.
3. Prepare matched per-sample DNA embeddings and structured metadata.
4. Edit a local copy of the example configs with your actual paths and matching
   model/vocabulary dimensions.
5. Run the CPU smoke example first; then train the three stages in order.

The smoke example verifies code interfaces using invented tensors. It does not
validate real datasets, establish model quality or reproduce a paper figure.
