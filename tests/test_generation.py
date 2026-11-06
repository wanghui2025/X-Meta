"""CPU tests using temporary, randomly initialized miniature models only."""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from gutclip.cmdline.sample_xmeta_dit import main
from gutclip.generation import (
    generate_profiles, load_models, prediction_type, predict_eps, predict_x0,
    residual_closure, validate_inputs,
)
from gutclip.models import build_model
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE


@pytest.fixture
def tiny_model(tmp_path):
    torch.manual_seed(10)
    edges = tmp_path / "bins.npy"
    mae_path, dit_path = tmp_path / "mae.pt", tmp_path / "dit.pt"
    np.save(edges, np.array([0.0, 0.1, 1.0]))
    cfg = OmegaConf.create({
        "T": 4, "beta_schedule": "linear",
        "train": {"prediction_type": "sample"},
        "model": {
            "type": "xmeta_dit", "taxa_dim": 8, "hidden_dim": 8, "depth": 1, "num_heads": 2,
            "dna_encoder": {"input_dim": 6, "output_dim": 8, "max_genes": 3},
            "student": {"input_dim": 6, "hidden_dim": 8, "output_dim": 8,
                        "num_heads": 2, "num_inds": 2, "dropout": 0.0},
            "meta_num_classes": [3], "meta_emb_dim": 8,
        },
        "latent_diffusion": {
            "enable": True, "mae_ckpt": str(mae_path), "bin_edges_path": str(edges), "scale_factor": 1.6,
            "encoder": {"hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0},
        },
    })
    mae = XMetaMAE(TaxaAttentionEncoder(3, hidden_dim=8, num_layers=1, num_heads=2, num_bins=2, dropout_rate=0.0))
    dit = build_model(cfg)
    torch.save({"model": {"module." + k: v for k, v in mae.state_dict().items()}}, mae_path)
    torch.save({"model": {"module." + k: v for k, v in dit.state_dict().items()}}, dit_path)
    # The full DiT checkpoint must restore its own student without this file.
    cfg.model.student.ckpt = str(tmp_path / "unavailable_standalone_student.pt")
    bundle = {
        "known_abundance": np.array([[0.6, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        "mask_missing": np.array([[False, True, True], [True, True, True]]),
        "dna": np.ones((2, 2, 6), dtype=np.float32),
        "dna_pad_mask": np.array([[False, True], [False, False]]),
        "meta_ids": np.array([[0], [2]], dtype=np.int64),
    }
    return cfg, dit_path, bundle


def test_residual_closure_preserves_observations():
    known = np.array([[0.6, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mask = np.array([[False, True, True], [False, False, True]])
    result = residual_closure([[0.6, 0.3, 0.3], [1.0, 1.0, 10.0]], known, mask)
    np.testing.assert_array_equal(result[~mask], known[~mask])
    np.testing.assert_allclose(result, [[0.6, 0.2, 0.2], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="No positive"):
        residual_closure([[0.6, 0.0, 0.0]], known[:1], mask[:1])


@pytest.mark.parametrize("kind", ["sample", "x0", "eps"])
def test_prediction_types_recover_the_same_x0_and_noise(kind):
    x0 = torch.tensor([[[0.2, -0.5]]])
    noise = torch.tensor([[[0.3, 0.8]]])
    alpha, sigma = torch.tensor(0.8), torch.tensor(0.6)
    noisy = alpha * x0 + sigma * noise
    out = noise if kind == "eps" else x0
    torch.testing.assert_close(predict_x0(out, noisy, alpha, sigma, kind, 1.6), x0)
    torch.testing.assert_close(predict_eps(out, noisy, alpha, sigma, kind), noise)
    cfg = OmegaConf.create({"prediction_type": "eps", "train": {"prediction_type": kind}})
    assert prediction_type(cfg) == kind


def test_cli_uses_complete_checkpoints_and_preserves_observations(tiny_model, tmp_path):
    cfg, dit_path, bundle = tiny_model
    cfg_path, input_path, output_path = tmp_path / "run.yaml", tmp_path / "input.npz", tmp_path / "output.npz"
    OmegaConf.save(cfg, cfg_path)
    np.savez(input_path, **bundle)
    args = ["--config", str(cfg_path), "--ckpt", str(dit_path), "--input", str(input_path),
            "--output", str(output_path), "--abundance-scale", "100", "--num-steps", "3", "--batch-size", "1"]
    assert main(args) == 0
    with np.load(output_path) as result:
        abundance = result["abundance"]
    np.testing.assert_array_equal(abundance[~bundle["mask_missing"]], bundle["known_abundance"][~bundle["mask_missing"]])
    np.testing.assert_allclose(abundance.sum(1), 1.0)
    assert np.isfinite(abundance).all() and (abundance >= 0).all()
    with pytest.raises(FileExistsError):
        main(args)


def test_unit_scaling_is_explicit_and_preserves_output(tiny_model):
    cfg, dit_path, bundle = tiny_model
    # Rescale the MAE bins and its input units together: latent inference and
    # closed relative outputs must match. This catches scale/closure confusion.
    torch.manual_seed(123)
    first = generate_profiles(cfg, dit_path, **bundle, abundance_scale=1, num_steps=3)
    edge_path = cfg.latent_diffusion.bin_edges_path
    np.save(edge_path, np.load(edge_path) * 100.0)
    torch.manual_seed(123)
    second = generate_profiles(cfg, dit_path, **bundle, abundance_scale=100, num_steps=3)
    np.testing.assert_allclose(first, second, atol=1e-7)


def test_missing_checkpoint_parameters_fail(tiny_model):
    cfg, dit_path, _ = tiny_model
    state = torch.load(dit_path, weights_only=False)
    removed = next(key for key in state["model"] if key.startswith("module.student."))
    del state["model"][removed]
    torch.save(state, dit_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_models(cfg, dit_path, 3, torch.device("cpu"))


def test_invalid_condition_inputs_are_rejected(tiny_model):
    cfg, _, bundle = tiny_model
    bundle["dna_pad_mask"][:] = True
    with pytest.raises(ValueError, match="valid chunk"):
        validate_inputs(cfg, **bundle)
    bundle["dna_pad_mask"][:] = False
    bundle["meta_ids"][0, 0] = 3
    with pytest.raises(ValueError, match="Metadata IDs"):
        validate_inputs(cfg, **bundle)


def test_generation_interpolates_short_position_table(tiny_model):
    cfg, dit_path, bundle = tiny_model
    # The core DiT supports linear interpolation when the input has more taxa
    # than its learned positional table; strict loading must preserve that path.
    state = torch.load(dit_path, weights_only=False)
    state["model"]["module.pos_embed"] = state["model"]["module.pos_embed"][:, :2].clone()
    torch.save(state, dit_path)
    cfg.model.dna_encoder.max_genes = 2
    result = generate_profiles(cfg, dit_path, **bundle, abundance_scale=1, num_steps=3)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result.sum(1), 1.0)
    np.testing.assert_array_equal(
        result[~bundle["mask_missing"]], bundle["known_abundance"][~bundle["mask_missing"]],
    )
