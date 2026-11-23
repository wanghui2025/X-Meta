import torch
import torch.nn as nn
import torch.nn.functional as F


class XMetaAlignmentLoss(nn.Module):
    """
    Composite alignment loss to reduce hubness/collapse when distilling high-dimensional latents.

    Combines cosine alignment, a light contrastive (InfoNCE-style) term, and a small MSE anchor.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        mse_weight: float = 0.5,
        rnc_weight: float = 0.5,
        cosine_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.tau = temperature
        self.mse_weight = mse_weight
        self.rnc_weight = rnc_weight
        self.cosine_weight = cosine_weight
        self.mse_loss = nn.MSELoss()

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor):
        target = torch.ones(student_feat.size(0), device=student_feat.device)
        loss_cos = F.cosine_embedding_loss(student_feat, teacher_feat, target)
        loss_mse = self.mse_loss(student_feat, teacher_feat)

        s_norm = F.normalize(student_feat, dim=1)
        t_norm = F.normalize(teacher_feat, dim=1)
        logits = torch.mm(s_norm, t_norm.t()) / self.tau
        labels = torch.arange(student_feat.size(0), device=student_feat.device)
        loss_rnc = F.cross_entropy(logits, labels)

        total = self.cosine_weight * loss_cos + self.rnc_weight * loss_rnc + self.mse_weight * loss_mse
        return total, {"cos": loss_cos.item(), "rnc": loss_rnc.item(), "mse": loss_mse.item()}
