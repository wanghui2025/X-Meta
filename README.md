# X-Meta

Core source for masked abundance representation learning, sequence-to-community
alignment and conditional abundance generation. This is a **pre-submission
source candidate**, with examples for new runs. It is not a published model
release or a reproduction of the manuscript's experimental results.

The distribution name is `x-meta`. Use `import xmeta` in Python. This branch contains the MAE,
sequence aggregator, DiT, training/generation entrypoints and required data
preparation utilities. Model weights, datasets, server configurations, experiment
benchmarks, figure scripts and internal development records are not included.

## Installation

Use Python 3.9. The lightweight checks were run in the existing `flora_plus`
environment with PyTorch 2.5.1; no fresh environment installation was performed.
To install from a source checkout into your own environment:

```bash
conda env create -f environment.yml
conda activate xmeta
# Select a PyTorch 2.5.1 build suitable for your hardware, then:
python -m pip install -r requirements.txt
```

If you already have a compatible environment, activate it and run only the pip
installation. The maintained dependency ranges are in `setup.py`. Optional
extras are `.[sequence]` for FASTA embedding extraction, `.[parquet]` for Parquet
input, and `.[dev]` for tests. Install them with, for example,
`python -m pip install -e '.[dev]'`. The code expects NumPy 2.0 and PyTorch
Geometric 2.6; do not interpret the ranges as a complete environment lockfile.

## Check the core interfaces without data or checkpoints

Run from the repository root:

```bash
python scripts/xmeta.py list
python scripts/xmeta.py smoke
python scripts/xmeta.py pretrain -- --help
python scripts/xmeta.py align -- --help
python scripts/xmeta.py train-generator -- --help
python scripts/xmeta.py generate -- --help
```

The CPU smoke example uses tiny, randomly initialized models and invented
tensors. It performs forward passes, checks shapes and finite losses, and
creates no weights or research results. See [examples](examples/README.md).

## Prepare inputs and train

Read [input formats and checkpoint compatibility](docs/INPUT_FORMATS.md), then
copy the three example YAML files to `configs/local/` and set your own paths.
All example paths are relative to the repository root. These are new, minimal
templates, not saved configurations of existing experiments.

1. Prepare an abundance matrix with explicit sample IDs, a fixed taxon order,
   training-only data for estimating bins, and per-sample DNA chunk tensors.
2. Train the MAE and retain its complete encoder/decoder checkpoint, ordered
   feature names and bin edges.
3. Train the sequence aggregator against that MAE. Update the DiT config to use
   the selected MAE and student checkpoints with their matching architectures.
4. Train DiT with the same taxa, bins and abundance units. Preserve the metadata
   vocabulary, diffusion schedule and complete training config for generation.

```bash
python scripts/xmeta.py bin -- \
  --count_matrix data/abundance_train.csv \
  --save_path data/bin_edges.npy --num_bins 100

python scripts/xmeta.py pretrain -- --config configs/local/pretrain.yaml
python scripts/xmeta.py align -- --config configs/local/align.yaml
python scripts/xmeta.py train-generator -- --config configs/local/dit.yaml --seed 42
```

The paths `checkpoints/mae.pt` and `checkpoints/student.pt` in the templates must
be replaced with checkpoints you have actually trained. Training writes its own
output filenames; it does not populate these placeholder paths automatically.
The pretraining entrypoint uses every input row, so provide a training-only
table for that stage. Alignment and DiT use the explicit train/validation ID
lists. Full training requires your own data and suitable compute.

Precomputed DNA tensors can be prepared with the optional
[sequence helper](docs/SEQUENCE_INPUTS.md). Its tokenizer, pooling and chunking
choices must match the intended sequence model and alignment run.

## Generate with your own trained weights

The generation CLI loads a complete DiT and MAE, accepts prepared observed
abundances and conditions, and allocates remaining abundance mass to missing
taxa while preserving observations. It reads the prediction type from the
training configuration. Follow [the generation input contract](docs/GENERATION.md)
for the NPZ fields, metadata IDs, abundance scaling and command example.

An additional source utility extracts abundance embeddings:

```bash
python scripts/xmeta.py extract-abundance -- \
  --config configs/local/pretrain.yaml --ckpt checkpoints/mae.pt \
  --out_dir outputs/abundance_embeddings
```

## Layout and validation

| Path | Contents |
| --- | --- |
| `xmeta/models/` | Abundance encoder/MAE, sequence aggregator and DiT |
| `xmeta/data/`, `xmeta/loss/`, `xmeta/engine/` | Core data loading, objectives and training |
| `pretrain_foundation.py`, `xmeta/cmdline/` | Training and generation entrypoints |
| `xmeta/generation.py` | Conditional sampling, checkpoint loading and decoding |
| `scripts/` | Launcher, bin preparation and embedding extraction |
| `configs/examples/` | Three editable training templates |
| `examples/`, `tests/` | Tiny CPU demonstration and focused regression checks |
| `docs/` | Input contracts, generation instructions and version notes |

After installing the dev extra, run `python -m pytest -q tests`. Tests create
their own temporary inputs and small synthetic states; no pretrained checkpoint
is required. Validation does not establish trained-model quality or reproduce
experimental results. See [version notes](docs/VERSION_NOTES.md) before applying
these sources to an existing checkpoint, and [validation](docs/VALIDATION.md)
for the checks actually performed.

## Availability and license status

No data or model download is claimed in this candidate. Users must supply
compatible inputs and weights for full training or generation. The code uses
third-party libraries under their respective licenses.

A project reuse license and final citation have not yet been selected by the
authors. This candidate does not assign an MIT, Apache or other open-source
license; that decision remains to be made before public distribution.
