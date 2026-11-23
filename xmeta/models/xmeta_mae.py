import torch
import torch.nn as nn


class TaxaMAEDecoder(nn.Module):
    def __init__(self, hidden_dim: int, num_bins: int = 100) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_bins + 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def generate_biased_mask_for_bins(
    x: torch.Tensor, mask_ratio: float = 0.30, mask_zero_ratio: float = 0.0,
) -> torch.Tensor:
    """
    x: [Batch, N] Bin IDs (LongTensor).
    Independently mask non-zero and zero bins; zeros remain visible by default.
    """
    is_expressed = x > 0
    if not 0.0 <= mask_zero_ratio <= 1.0:
        raise ValueError("mask_zero_ratio must be between 0 and 1")
    probs = torch.zeros_like(x, dtype=torch.float)
    probs[is_expressed] = mask_ratio
    probs[x == 0] = mask_zero_ratio
    return torch.bernoulli(probs).bool()


class XMetaMAE(nn.Module):
    def __init__(
        self, encoder: nn.Module, mask_ratio: float = 0.30, mask_zero_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        if not 0.0 <= mask_zero_ratio <= 1.0:
            raise ValueError("mask_zero_ratio must be between 0 and 1")
        self.mask_zero_ratio = float(mask_zero_ratio)
        num_classes = encoder.val_embedding.num_embeddings
        self.decoder = TaxaMAEDecoder(encoder.hidden_dim, num_bins=num_classes - 1)
        self.criterion = nn.CrossEntropyLoss(reduction="none")

    def forward(self, x: torch.Tensor):
        if torch.is_floating_point(x):
            raise ValueError("XMetaMAE expects bin IDs (LongTensor), got float tensor.")

        x = x.long()
        mask = generate_biased_mask_for_bins(x, self.mask_ratio, self.mask_zero_ratio)
        latent_seq = self.encoder(x, mask_indices=mask, mode="backbone_seq")

        pred_logits = self.decoder(latent_seq)
        B, N, C = pred_logits.shape
        loss_element = self.criterion(pred_logits.view(-1, C), x.view(-1))
        loss_element = loss_element.view(B, N)

        mask_float = mask.float()
        masked_loss = (loss_element * mask_float).sum() / (mask_float.sum() + 1e-6)

        pred_ids = pred_logits.argmax(dim=-1)
        return masked_loss, pred_ids, mask
