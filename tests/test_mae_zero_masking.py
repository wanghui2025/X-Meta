"""MAE zero masking is opt-in and leaves checkpoint tensors unchanged."""

import sys

import pytest
import torch

from pretrain_foundation import _parse_args
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE, generate_biased_mask_for_bins


def make_mae(zero_rate=0.0):
    encoder = TaxaAttentionEncoder(4, hidden_dim=8, num_layers=1, num_heads=2,
                                   num_bins=3, dropout_rate=0.0)
    return XMetaMAE(encoder, mask_ratio=0.0, mask_zero_ratio=zero_rate)


def test_default_mask_matches_original_rng_behavior():
    bins = torch.tensor([[0, 1, 2, 0, 3]]).repeat(100, 1)
    probs = torch.zeros_like(bins, dtype=torch.float)
    probs[bins > 0] = 0.5
    torch.manual_seed(42)
    expected = torch.bernoulli(probs).bool()
    torch.manual_seed(42)
    assert torch.equal(generate_biased_mask_for_bins(bins, 0.5), expected)


def test_zero_rate_reaches_bernoulli(monkeypatch):
    bins = torch.tensor([[0, 1, 2, 0]])
    captured = []
    def sample(probs):
        captured.append(probs.clone())
        return torch.zeros_like(probs)
    monkeypatch.setattr(torch, 'bernoulli', sample)
    generate_biased_mask_for_bins(bins, 0.5, 0.1)
    torch.testing.assert_close(captured[0], torch.tensor([[0.1, 0.5, 0.5, 0.1]]))


def test_zero_targets_contribute_to_loss_and_backward():
    model = make_mae(1.0)
    bins = torch.tensor([[0, 1, 0, 2]])
    loss, _, mask = model(bins)
    assert torch.equal(mask, bins == 0)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    grad = model.decoder.net[-1].bias.grad
    assert grad is not None and grad[0] < 0
    assert all('mask_zero_ratio' not in k for k in model.state_dict())


def test_empty_default_mask_has_finite_zero_loss():
    loss, _, mask = make_mae()(torch.zeros(1, 4, dtype=torch.long))
    assert not mask.any()
    assert loss.item() == 0.0


@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan')])
def test_invalid_zero_rates_rejected(value):
    with pytest.raises(ValueError, match='mask_zero_ratio'):
        make_mae(value)


@pytest.mark.parametrize('yaml_rate,cli_rate,expected', [
    (None, None, 0.0), (0.1, None, 0.1), (0.1, '0.0', 0.0), (0.0, '0.1', 0.1),
])
def test_training_config_and_explicit_cli_override(tmp_path, monkeypatch, yaml_rate, cli_rate, expected):
    config = tmp_path / 'config.yaml'
    config.write_text('data:\n  feature_path: unused.csv\n  bin_edges_path: unused.npy\n'
                      + (f'train:\n  mask_zero_ratio: {yaml_rate}\n' if yaml_rate is not None else ''))
    argv = ['pretrain_foundation.py', '--config', str(config)]
    if cli_rate is not None:
        argv += ['--mask_zero_ratio', cli_rate]
    monkeypatch.setattr(sys, 'argv', argv)
    assert _parse_args().mask_zero_ratio == expected
