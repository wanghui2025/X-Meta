#!/usr/bin/env python3
"""CPU interface smoke check with invented tensors and untrained, tiny models.

No external data, checkpoints, network requests or output files are used.
Losses printed here are diagnostics, not research metrics or trained-model scores.
Run from the repository root after installing the package:
    python examples/smoke_test.py
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from gutclip.loss.xmeta_alignment_loss import XMetaAlignmentLoss
from gutclip.models.chunk_aggregator import ChunkAggregator
from gutclip.models.diffusion.xmeta_dit import XMetaDiT
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    batch_size, taxa, bins, hidden, input_dim = 2, 4, 3, 16, 8
    tokens = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    chunks = torch.randn(batch_size, 3, input_dim)
    padding_mask = torch.tensor([[False, False, False], [False, False, True]])

    encoder = TaxaAttentionEncoder(
        num_otus=taxa, hidden_dim=hidden, num_layers=1, num_heads=4,
        num_bins=bins, dropout_rate=0.0,
    )
    # Mask every nonzero position so a nonempty loss is guaranteed in this tiny demo.
    mae = XMetaMAE(encoder, mask_ratio=1.0, mask_zero_ratio=0.0).eval()
    student = ChunkAggregator(
        input_dim=input_dim, hidden_dim=hidden, mae_latent_dim=hidden,
        num_heads=4, num_inds=2, dropout=0.0,
    ).eval()
    dit = XMetaDiT(
        dna_encoder={"max_genes": taxa},
        student={
            "input_dim": input_dim, "hidden_dim": hidden, "output_dim": hidden,
            "num_heads": 4, "num_inds": 2, "dropout": 0.0,
        },
        meta_num_classes=[3], meta_dim=8, taxa_dim=hidden, hidden_dim=hidden,
        depth=1, num_heads=4,
    ).eval()
    # Pass the same untrained student to DiT in memory: no checkpoint file is written.
    dit.student.load_state_dict(student.state_dict(), strict=True)

    with torch.no_grad():
        mae_loss, predicted_bins, masked = mae(tokens)
        teacher_features = mae.encoder(tokens, mode="feat")
        student_features = student(chunks, mask=padding_mask)
        alignment_loss, _ = XMetaAlignmentLoss()(student_features, teacher_features)

        target_latent = mae.encoder(tokens, mode="backbone_seq")
        missing = torch.tensor([[False, True, False, True], [True, False, True, False]])
        known_tokens = tokens.masked_fill(missing, 0)
        known_latent = mae.encoder(
            known_tokens, mask_indices=missing, mode="backbone_seq",
        )
        # One forward pass at an illustrative noise level; no iterative generation.
        alpha_bar = torch.tensor(0.5)
        noisy_latent = alpha_bar.sqrt() * target_latent + (1 - alpha_bar).sqrt() * torch.randn_like(target_latent)
        prediction = dit(
            noisy_latent, torch.tensor([5, 5]), chunks, padding_mask,
            known_latent=known_latent, mask_missing=missing,
            meta=torch.tensor([[1], [2]]),
        )
        # Simple diagnostic MSE for a clean-latent prediction, not the full trainer loss.
        latent_mse = F.mse_loss(prediction, target_latent)
        decoded_logits = mae.decoder(prediction)

    assert predicted_bins.shape == tokens.shape and masked.any()
    assert teacher_features.shape == student_features.shape == (batch_size, hidden)
    assert prediction.shape == (batch_size, taxa, hidden)
    assert decoded_logits.shape == (batch_size, taxa, bins + 1)
    assert not any(parameter.requires_grad for parameter in dit.student.parameters())
    for tensor in (mae_loss, alignment_loss, latent_mse, prediction, decoded_logits):
        assert torch.isfinite(tensor).all(), "Non-finite smoke-test output"

    print("CPU smoke check passed: MAE -> sequence alignment -> DiT -> MAE decoder")
    print(f"MAE masked loss: {mae_loss.item():.6f}")
    print(f"Alignment loss: {alignment_loss.item():.6f}")
    print(f"DiT diagnostic latent MSE: {latent_mse.item():.6f}")
    print("Invented tensors and untrained weights only; no paper metrics or files produced.")


if __name__ == "__main__":
    main()
