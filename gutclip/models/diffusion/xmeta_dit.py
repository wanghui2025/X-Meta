import torch
import torch.nn as nn
import math
from typing import Optional, Dict, Any

from gutclip.models.chunk_aggregator import ChunkAggregator


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DNAEncoder(nn.Module):
    """Project DNABERT features (768) into DiT hidden space (e.g., 512)."""

    def __init__(self, input_dim: int = 768, output_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DiTBlock(nn.Module):
    """DiT block with AdaLN modulation (no cross-attn).

    AdaLN predicts shift/scale/gate for self-attn和MLP两条支路，使用全局条件向量 c。
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )
        # shift/scale/gate for attn & mlp: 6 * hidden_size
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        # zero-init to start as identity
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        x_norm1 = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(x_norm1, x_norm1, x_norm1)[0]

        x_norm2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm2)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class XMetaDiT(nn.Module):
    """
    Pure latent diffusion DiT:
      x: (B, num_otus=1000, taxa_dim=512)  noisy MAE latent
      t: (B,) timesteps
      dna_feat: (B, L, 768) DNA embeddings
      dna_mask: (B, L) bool mask (True = padding)
    """

    def __init__(
        self,
        dna_encoder: Dict[str, Any],
        student: Optional[Dict[str, Any]] = None,
        meta_num_classes: Optional[int] = None,
        meta_dim: Optional[int] = None,
        taxa_dim: int = 512,
        hidden_dim: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        cond_dropout_prob: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.taxa_dim = taxa_dim
        self.hidden_dim = hidden_dim
        self.meta_num_classes = meta_num_classes
        self.cond_dropout_prob = float(cond_dropout_prob)

        # ---- Frozen student encoder (ChunkAggregator) ----
        student_cfg = student or {}
        self.student_dim = int(student_cfg.get("output_dim", 512))
        input_dim = int(student_cfg.get("input_dim", 768))
        hidden_student = int(student_cfg.get("hidden_dim", 512))
        num_heads_student = int(student_cfg.get("num_heads", 4))
        num_inds = int(student_cfg.get("num_inds", 64))
        dropout = float(student_cfg.get("dropout", 0.1))

        self.student = ChunkAggregator(
            input_dim=input_dim,
            hidden_dim=hidden_student,
            mae_latent_dim=self.student_dim,
            num_heads=num_heads_student,
            num_inds=num_inds,
            dropout=dropout,
        )
        ckpt_path = student_cfg.get("ckpt") or student_cfg.get("checkpoint")
        if ckpt_path:
            state = torch.load(ckpt_path, map_location="cpu")
            state = state.get("model", state.get("state_dict", state))
            missing, unexpected = self.student.load_state_dict(state, strict=False)
            if missing:
                print(f"[Student] missing keys: {missing[:8]}")
            if unexpected:
                print(f"[Student] unexpected keys: {unexpected[:8]}")
        self.student.eval()
        for p in self.student.parameters():
            p.requires_grad_(False)

        self.dna_proj = nn.Linear(self.student_dim, hidden_dim)

        self.x_proj = nn.Linear(taxa_dim, hidden_dim)
        self.known_proj = nn.Linear(taxa_dim, hidden_dim)
        self.mask_embed = nn.Linear(1, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 3, hidden_dim)

        # optional metadata embedding
        self.meta_embeddings = nn.ModuleList()
        self.meta_proj = None
        self.combine_proj = None
        # learnable positional embedding over OTU dimension (gives DiT sense of which taxa is where)
        self.pos_embed = nn.Parameter(torch.zeros(1, dna_encoder.get("max_genes", 1024), hidden_dim))
        if meta_num_classes:
            # allow int or list[int]
            if isinstance(meta_num_classes, int):
                meta_num_classes = [meta_num_classes]
            emb_dim = meta_dim if meta_dim is not None else hidden_dim
            for num_cls in meta_num_classes:
                if isinstance(num_cls, int) and num_cls > 0:
                    self.meta_embeddings.append(nn.Embedding(num_cls, emb_dim))
                else:
                    self.meta_embeddings.append(None)
            if any(m is not None for m in self.meta_embeddings):
                self.meta_proj = nn.Linear(emb_dim, hidden_dim) if emb_dim != hidden_dim else nn.Identity()
                self.combine_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_dim, taxa_dim)

        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        for name, module in self.named_children():
            if name != "student":
                module.apply(_basic_init)

        # zero-init AdaLN and final linear as in DiT practice
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        # position embedding init (small std to avoid overwhelming inputs)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        dna_chunks: torch.Tensor,
        dna_mask: torch.Tensor,
        known_latent: Optional[torch.Tensor] = None,
        mask_missing: Optional[torch.Tensor] = None,
        meta: Optional[torch.Tensor] = None,
        cond_drop_mask: Optional[torch.Tensor] = None,
        use_dna_condition: bool = True,
        use_metadata_condition: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, num_otus, taxa_dim) noisy latent
            t: (B,) diffusion timestep
            dna_chunks: (B, L, 768) chunk embeddings (padded)
            dna_mask:   (B, L) bool pad mask (True=padding)
            known_latent: optional known OTU latent
            mask_missing: optional mask of missing OTUs
            meta: optional metadata ids
        """
        # ---- condition embedding ----
        t_emb = self.t_embedder(t)  # (B, hidden_dim)
        if use_metadata_condition and self.meta_embeddings and meta is not None:
            meta_feats = []
            for i, emb_layer in enumerate(self.meta_embeddings):
                if emb_layer is None:
                    continue
                field_ids = meta[:, i]
                meta_feats.append(emb_layer(field_ids))
            if meta_feats:
                meta_feat = torch.stack(meta_feats, dim=0).mean(dim=0)  # (B, emb_dim)
                meta_feat = self.meta_proj(meta_feat) if self.meta_proj is not None else meta_feat
                if self.combine_proj is not None:
                    t_emb = self.combine_proj(torch.cat([t_emb, meta_feat], dim=-1))
                else:
                    t_emb = t_emb + meta_feat

        if use_dna_condition:
            with torch.no_grad():
                dna_vec = self.student(dna_chunks, mask=dna_mask)  # (B, student_dim)
            dna_vec = self.dna_proj(dna_vec)  # (B, hidden_dim)
        else:
            dna_vec = torch.zeros_like(t_emb)

        # classifier-free dropout on DNA condition (optionally synced via cond_drop_mask)
        drop_mask = cond_drop_mask
        if use_dna_condition and drop_mask is None and self.training and self.cond_dropout_prob > 0.0:
            drop_mask = torch.rand(dna_vec.size(0), device=dna_vec.device) < self.cond_dropout_prob
        if use_dna_condition and drop_mask is not None and drop_mask.any():
            dna_vec = dna_vec.clone()
            dna_vec[drop_mask] = 0.0

        cond = t_emb + dna_vec  # fuse global conditions

        # ---- token features ----
        x_part = self.x_proj(x)
        known_part = self.known_proj(known_latent) if known_latent is not None else torch.zeros_like(x_part)
        mask_part = self.mask_embed(mask_missing.unsqueeze(-1).float()) if mask_missing is not None else torch.zeros_like(x_part)
        x = torch.cat([x_part, known_part, mask_part], dim=-1)
        x = self.fuse_proj(x)

        # positional encoding over OTU dimension
        if x.size(1) <= self.pos_embed.size(1):
            x = x + self.pos_embed[:, : x.size(1), :]
        else:
            pos = nn.functional.interpolate(self.pos_embed.transpose(1, 2), size=x.size(1), mode="linear", align_corners=False).transpose(1, 2)
            x = x + pos

        for block in self.blocks:
            x = block(x, cond)

        x = self.final_layer(x, cond)  # (B, num_otus, taxa_dim)
        return x

    def train(self, mode: bool = True):
        # keep student frozen/eval no matter what
        super().train(mode)
        self.student.eval()
        for p in self.student.parameters():
            p.requires_grad_(False)
        return self
