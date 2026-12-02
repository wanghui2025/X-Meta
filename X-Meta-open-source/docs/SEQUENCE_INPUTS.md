# Sequence inputs

Sequence alignment consumes per-sample, precomputed DNA chunk tensors. The
core workflows do not download a DNA encoder. Each file is named
`<sample_id>.pt` and contains a finite floating tensor `[chunks, input_dim]`.
The input dimension must match the alignment and DiT student configurations.
Record the pretrained model ID/revision, tokenizer, preprocessing, pooling and
chunk size alongside these tensors.

## Optional FASTA extraction helper

Install the sequence extra with `python -m pip install -e '.[sequence]'`.
From the repository root:

```bash
python scripts/xmeta.py prepare-dna -- \
  --fasta_dir data/fasta --output_dir data/dna \
  --model /path/to/your/dna_encoder --kmer 6 \
  --chunk_size 1024 --batch_size 128 --gpus 1
```

This existing helper converts reads into overlapping k-mer strings, passes
them to the chosen tokenizer, takes the first token's representation, and
averages groups of `chunk_size` reads. It is a custom preprocessing route,
including when a DNABERT-2 model is supplied; it does not identify a special
DNABERT-2 "6-mer model" or automatically select its standard raw-sequence
tokenization. The caller must explicitly choose a model compatible with this
route. Changing the encoder or preprocessing changes the alignment inputs.

The sample ID is the part of the FASTA filename before the first underscore.
Use distinct IDs that match the abundance and split tables. Only `.fa` and
`.fasta` inputs are scanned. Colliding filename prefixes are rejected before
workers start (for example, `example_1.fa` and `example_2.fa` would both map to
`example.pt`). In the preserved extraction convention, an
incomplete final chunk is discarded; a sample with no complete chunks produces
one zero vector. Choose inputs and chunk sizes accordingly. A zero vector does
not represent measured sequence evidence.

This helper requires CUDA and uses half precision. Model loading allows custom
model repository code (`trust_remote_code=True`). Remote model IDs require a
download or a populated cache; no models are bundled or fetched by the smoke
example. Extraction with an external pretrained model has not been validated
as part of this code-only preparation.

## Aligned sample embeddings

After training a sequence aggregator, use its exact dimensions and attention
head count:

```bash
python scripts/xmeta.py extract-sequence -- \
  --data-dir data/dna --meta data/val.csv --ckpt checkpoints/student.pt \
  --input-dim 768 --hidden-dim 512 --mae-latent-dim 512 \
  --num-heads 8 --num-inds 64 --out outputs/sequence_embeddings.npz
```

The resulting vectors are sample embeddings for downstream use. DiT expects
the original chunk tensors and applies its own frozen aggregator, not these
pooled sample embeddings.
