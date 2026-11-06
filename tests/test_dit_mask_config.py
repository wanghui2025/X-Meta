"""Exercise masking configuration through the real DiT data setup and collate."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from gutclip.data.tree_diffusion_dataset import MAEOnlyCollate, TreeDiffusionDataModule


@pytest.fixture
def config(tmp_path):
    # Match the review example: 800 zero taxa and 200 nonzero taxa.
    row = [0.0] * 800 + [0.005] * 200
    frame = pd.DataFrame([row], columns=[f'taxon_{i}' for i in range(1000)])
    frame.insert(0, 'sample_id', ['sample_a'])
    table = tmp_path / 'abundance.csv'
    frame.to_csv(table, index=False)
    edges = tmp_path / 'edges.npy'
    np.save(edges, np.array([0, .001, .01, 1]))
    meta = tmp_path / 'meta.csv'
    pd.DataFrame({'sample_id': ['sample_a']}).to_csv(meta, index=False)
    dna = tmp_path / 'dna'
    dna.mkdir()
    torch.save(torch.ones(2, 6), dna / 'sample_a.pt')
    return {
        'T': 10, 'beta_schedule': 'linear', 'beta_start': .0001, 'beta_end': .02,
        'data': {
            'type': 'mae_only', 'tree_dir': str(tmp_path), 'feature_path': str(table),
            'bin_edges_path': str(edges), 'train_meta': str(meta), 'val_meta': str(meta),
            'dna_dir': str(dna),
        },
    }


def prepare(config):
    module = TreeDiffusionDataModule(config)
    module.setup()
    item = module.train_set[0]
    return module, item


@pytest.mark.parametrize('omegaconf', [False, True])
def test_data_overrides_top_level_and_changes_mask_counts(config, omegaconf):
    config.update(mask_nonzero_ratio=.9, mask_zero_ratio=.1,
                  min_mask_nonzero=150, mask_nonzero_weight=5.)
    config['data'].update(mask_nonzero_ratio=.5, mask_zero_ratio=.2,
                          min_mask_nonzero=3, mask_nonzero_weight=7.)
    module, item = prepare(OmegaConf.create(config) if omegaconf else config)
    batch = module.collate_fn([item])
    mask = batch.mask_missing[0]
    assert mask[:800].sum().item() == 160
    assert mask[800:].sum().item() == 100
    assert torch.all(batch.mask_weight[0, 800:][mask[800:]] == 7)
    assert torch.all(batch.mask_weight[0, :800] == 1)
    assert torch.all(batch.mask_weight[0][~mask] == 1)


@pytest.mark.parametrize('legacy', [False, True])
def test_missing_data_settings_preserve_legacy_behavior(config, legacy):
    params = {'mask_nonzero_ratio': .4, 'mask_zero_ratio': .25,
              'min_mask_nonzero': 2, 'mask_nonzero_weight': 3.} if legacy else {}
    config.update(params)
    module, item = prepare(config)
    reference = MAEOnlyCollate(
        torch.tensor([0, .001, .01, 1]),
        mask_nonzero_ratio=params.get('mask_nonzero_ratio', .6),
        mask_zero_ratio=params.get('mask_zero_ratio', .1),
        min_mask_nonzero=params.get('min_mask_nonzero', 1),
        nonzero_weight=params.get('mask_nonzero_weight', 5.),
    )
    torch.manual_seed(42)
    actual = module.collate_fn([item])
    torch.manual_seed(42)
    expected = reference([item])
    assert torch.equal(actual.mask_missing, expected.mask_missing)
    assert torch.equal(actual.mask_weight, expected.mask_weight)


def test_explicit_zero_and_per_key_fallback(config):
    config.update(mask_nonzero_ratio=.4, mask_zero_ratio=.2,
                  min_mask_nonzero=3, mask_nonzero_weight=5.)
    config['data'].update(mask_zero_ratio=0., min_mask_nonzero=0, mask_nonzero_weight=0.)
    module, item = prepare(config)
    assert module.collate_fn.min_mask_nonzero == 0
    batch = module.collate_fn([item])
    assert batch.mask_missing[0, :800].sum().item() == 0
    assert batch.mask_missing[0, 800:].sum().item() == 80
    assert torch.all(batch.mask_weight[batch.mask_missing] == 0)


def test_data_minimum_nonzero_count(config):
    config['data'].update(mask_nonzero_ratio=0., mask_zero_ratio=0., min_mask_nonzero=3)
    module, item = prepare(config)
    batch = module.collate_fn([item])
    assert batch.mask_missing[0, :800].sum().item() == 0
    assert batch.mask_missing[0, 800:].sum().item() == 3
