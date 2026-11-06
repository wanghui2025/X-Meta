# Source candidate and compatibility

This pre-submission snapshot contains the core three-stage workflows. The
example settings describe new runs and are not evidence of the configuration
used to produce any prior experiment. Model weights and final experiment
records are external to this branch.

The current implementation includes these previously accepted corrections:

- DiT initialization preserves a separately loaded, frozen student instead of
  reinitializing its linear layers.
- Sequence-alignment teacher inputs use the MAE's zero state and nonzero bin
  IDs consistently.
- MAE zero-position masking is configurable and defaults to zero.
- DiT masking settings are read from the `data` section, with legacy top-level
  fallback where applicable.
- Generated proportions retain observed abundances and allocate remaining mass
  only to missing positions.

These corrections can change newly trained models or newly generated outputs.
Loading an old checkpoint does not recreate the experiment's original config,
data preprocessing or output postprocessing. A complete DiT state includes its
frozen student. Use the actual head counts and other settings from that run;
attention head count cannot be validated from weight shapes alone.

For this source candidate, legacy tree-model paths and unrelated package
imports were removed. The supported DiT data path is `data.type: mae_only`.
Zero-worker data loaders omit `prefetch_factor`. The bin preparation utility
now chooses CSV or TSV parsing by suffix and rejects empty/invalid inputs;
the quantile, deduplication and endpoint-extension algorithm is retained.

The standalone generation entrypoint extracts the existing conditional DDIM
generation logic from its former experiment wrapper. It uses the configured
prediction type, validates complete model state loading and makes the mapping
between input proportions and MAE training units explicit. It is not a figure
evaluation tool. See [generation](GENERATION.md).

The optional FASTA helper requires an explicit pretrained model choice. It
retains k-mer preprocessing and first-token pooling; its operation with an
external pretrained model is not validated by the CPU demonstration.
