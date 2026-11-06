"""CPU regressions for pretrained student preservation and checkpoint loading."""

import pytest
import torch

from gutclip.models.chunk_aggregator import ChunkAggregator
from gutclip.models.diffusion.xmeta_dit import XMetaDiT


def make_model(checkpoint=None):
    return XMetaDiT(
        dna_encoder={"max_genes": 3},
        student={
            "input_dim": 6, "hidden_dim": 8, "output_dim": 8,
            "num_heads": 2, "num_inds": 2, "dropout": 0.0,
            "ckpt": checkpoint,
        },
        taxa_dim=8, hidden_dim=8, depth=1, num_heads=2,
    )


@pytest.mark.parametrize("wrapper", [None, "model", "state_dict"])
def test_pretrained_student_survives_initialization(tmp_path, wrapper):
    student = ChunkAggregator(6, 8, 8, 2, 2, 0.0).eval()
    # Nonzero biases make accidental bias resets observable as well.
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.uniform_(-0.3, 0.3)
    state = student.state_dict()
    path = tmp_path / "student.pt"
    torch.save({wrapper: state} if wrapper else state, path)
    model = make_model(str(path))
    model.train()
    assert not model.student.training
    assert all(not p.requires_grad for p in model.student.parameters())
    for key, value in state.items():
        assert torch.equal(model.student.state_dict()[key], value), key
    chunks = torch.randn(2, 4, 6)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model.student(chunks, mask), student(chunks, mask))
    assert torch.count_nonzero(model.final_layer.linear.weight) == 0
    assert torch.count_nonzero(model.blocks[0].adaLN_modulation[-1].weight) == 0


def test_full_checkpoint_restores_student_and_predictions(tmp_path):
    source = make_model().eval()
    # Stand in for a saved trained model, including its frozen student.
    # Nonzero final/AdaLN weights prevent a trivial all-zero output comparison.
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.uniform_(-0.3, 0.3)
    path = tmp_path / "dit.pt"
    torch.save({"model": source.state_dict()}, path)
    restored = make_model().eval()
    restored.load_state_dict(torch.load(path, map_location="cpu")["model"], strict=True)
    for key, value in source.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value), key
    inputs = dict(
        x=torch.randn(2, 3, 8), t=torch.tensor([1, 2]),
        dna_chunks=torch.randn(2, 4, 6),
        dna_mask=torch.zeros(2, 4, dtype=torch.bool),
    )
    with torch.no_grad():
        expected = source(**inputs)
        assert torch.isfinite(expected).all()
        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(restored(**inputs), expected, rtol=0, atol=0)
