import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MAB(nn.Module):
    """Multihead Attention Block used by Set Transformer."""

    def __init__(self, dim_q: int, dim_kv: int, dim: int, num_heads: int, use_ln: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.fc_q = nn.Linear(dim_q, dim)
        self.fc_k = nn.Linear(dim_kv, dim)
        self.fc_v = nn.Linear(dim_kv, dim)
        self.fc_o = nn.Linear(dim, dim)
        self.ln0 = nn.LayerNorm(dim) if use_ln else None
        self.ln1 = nn.LayerNorm(dim) if use_ln else None

    def forward(self, q: torch.Tensor, k: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            q: (B, Nq, Dq)
            k: (B, Nk, Dk)
            mask: (B, Nk) bool; True indicates padding positions to ignore.
        """
        q = self.fc_q(q)
        k_lin = self.fc_k(k)
        v_lin = self.fc_v(k)

        dim_split = self.dim // self.num_heads
        q_ = torch.cat(q.split(dim_split, 2), 0)  # (B*H, Nq, D/H)
        k_ = torch.cat(k_lin.split(dim_split, 2), 0)
        v_ = torch.cat(v_lin.split(dim_split, 2), 0)

        logits = q_.bmm(k_.transpose(1, 2)) / math.sqrt(dim_split)  # (B*H, Nq, Nk)
        if mask is not None:
            attn_mask = mask.unsqueeze(1).repeat(self.num_heads, q.size(1), 1)  # (B*H, Nq, Nk)
            logits = logits.masked_fill(attn_mask, torch.finfo(logits.dtype).min)

        attn = torch.softmax(logits, dim=-1)
        out = torch.cat((q_ + attn.bmm(v_)).split(q.size(0), 0), dim=2)
        if self.ln0 is not None:
            out = self.ln0(out)

        out = out + F.relu(self.fc_o(out))
        if self.ln1 is not None:
            out = self.ln1(out)
        return out


class ISAB(nn.Module):
    """Induced Set Attention Block: O(N) set interaction via inducing points."""

    def __init__(self, dim_in: int, dim_out: int, num_heads: int, num_inds: int, use_ln: bool = False) -> None:
        super().__init__()
        self.I = nn.Parameter(torch.empty(1, num_inds, dim_out))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(dim_out, dim_in, dim_out, num_heads, use_ln)
        self.mab1 = MAB(dim_in, dim_out, dim_out, num_heads, use_ln)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.mab0(self.I.repeat(x.size(0), 1, 1), x, mask=mask)
        return self.mab1(x, h)


class PMA(nn.Module):
    """Pooling by Multihead Attention with learnable seed vectors."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int, use_ln: bool = False) -> None:
        super().__init__()
        self.S = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, use_ln)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.mab(self.S.repeat(x.size(0), 1, 1), x, mask=mask)


class ChunkAggregator(nn.Module):
    """
    Set-level aggregator for precomputed DNA chunk embeddings (.pt).

    Input:  (B, N_chunks, input_dim)
    Mask:   (B, N_chunks) bool, True for padding.
    Output: (B, mae_latent_dim)
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 512,
        mae_latent_dim: int = 768,
        num_heads: int = 8,
        num_inds: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.isab1 = ISAB(hidden_dim, hidden_dim, num_heads, num_inds, use_ln=True)
        self.isab2 = ISAB(hidden_dim, hidden_dim, num_heads, num_inds, use_ln=True)
        self.pma = PMA(hidden_dim, num_heads, num_seeds=1, use_ln=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mae_latent_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.proj(x)
        x = self.isab1(x, mask)
        x = self.isab2(x, mask)
        x = self.pma(x, mask).squeeze(1)
        x = self.dropout(x)
        return self.head(x)
