# Lightweight validation

Checked on 2026-11-06 using Python 3.9.21 and PyTorch 2.5.1 in the existing
`flora_plus` environment, with GPUs hidden for the tests.

- 36 focused CPU tests passed: binning, masking, student initialization,
  checkpoint restoration, generation, unit conversion, positional interpolation
  and FASTA filename collision detection.
- The tiny three-stage forward smoke example passed.
- All eight data/model workflow entrypoints displayed `--help` successfully.
- CSV and TSV inputs produced identical bin edges for the same small table.
- The retained flat-abundance data path matched its original implementation
  for the same toy inputs and random seed.
- The migrated sampling core matched the original generation loop on tiny
  models for all three supported prediction-type labels.
- Python sources parsed, example YAMLs loaded, and offline wheel building passed.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests
python scripts/xmeta.py smoke
python -m pip wheel . --no-deps --no-build-isolation --no-index --wheel-dir /tmp/xmeta-wheels
```

The tests use invented arrays and temporary miniature model states. They do not
validate real datasets, train a foundation model, evaluate existing weights,
reproduce manuscript figures, or test external DNA encoder downloads. A clean
environment installation and full GPU/distributed training were not run.
