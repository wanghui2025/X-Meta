import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict, Any

class TaxaSelfAttentionBlock(nn.Module):
    """
    标准的 Transformer Encoder Block
    """
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        # batch_first=True: [Batch, Seq_Len, Feature]
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=dropout)
        self.attn_norm = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # x: [Batch, N+1, Dim]

        # 1. Self-Attention (Global Interaction)
        attn_out, attn_weights = self.attn(x, x, x, need_weights=return_attn)
        x = self.attn_norm(x + self.dropout(attn_out))

        # 2. FFN
        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + self.dropout(ffn_out))

        return x, attn_weights

class TaxaAttentionEncoder(nn.Module):
    def __init__(
        self,
        num_otus: int,          # 特征数量
        hidden_dim: int = 64,   # [关键调整] 设为 64 以对齐 Phylo-Spec 的参数量级
        num_layers: int = 2,    # [关键调整] 2层足够模拟树的深度，防止过平滑
        num_heads: int = 4,     # 64 dim / 4 heads = 16 dim/head
        num_bins: int = 100,    # 非零 Bin 数量 (0 代表缺失/零值)
        out_dim: int = 2,       # 分类任务输出 (例如二分类 logits)
        projection_dim: int = 768, # [新增] 对齐任务输出 (例如对齐 PubMedBERT/DNA Encoder)
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()

        self.num_otus = num_otus
        self.hidden_dim = hidden_dim

        # --- 1. Embedding 层: Bin 值 + OTU ID ---
        self.id_embedding = nn.Parameter(torch.randn(num_otus, hidden_dim) * 0.02)
        self.val_embedding = nn.Embedding(num_embeddings=num_bins + 1, embedding_dim=hidden_dim)
        self.feature_scale = nn.Parameter(torch.ones(num_otus, hidden_dim))

        # CLS Token: 汇总全图信息
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        # --- 2. 交互层 (Transformer Backbone) ---
        self.layers = nn.ModuleList([
            TaxaSelfAttentionBlock(hidden_dim, num_heads, dropout_rate)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

        # --- 3. 双输出头 (Dual Heads) ---

        # Head A: 用于疾病分类 (模仿 Phylo-Spec 的 MLP 结构)
        # 结构: 64 -> 128 -> 64 -> Out
        self.classifier_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, out_dim)
        )

        # Head B: 用于多模态对齐 (Contrastive Learning)
        # 结构: 64 -> 128 -> 768 (映射到文本/DNA空间)
        self.alignment_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, projection_dim)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.id_embedding, std=0.02)
        nn.init.normal_(self.val_embedding.weight, std=0.02)
        nn.init.ones_(self.feature_scale)

    def forward(
        self,
        x: torch.Tensor,
        mode: str = 'cls',
        return_attn: bool = False,
        return_node_emb: bool = False,
        mask_indices: Optional[torch.Tensor] = None,
    ):
        """
        参数:
            x: [Batch, N_OTUs] Bin IDs (LongTensor)
            mode:
                - 'cls': 走分类头，返回 logits [B, out_dim] (用于 Fig 2, Fig 5)
                - 'embed': 走对齐头，返回 normalized embedding [B, proj_dim] (用于 Fig 6, Fig 1)
                - 'backbone_seq': 返回序列特征 [B, N, H] (用于 MAE 预训练)
            return_attn: 是否返回注意力图 (用于 Fig 4 互作网络)
            return_node_emb: 是否返回每个节点的特征 (用于细粒度分析)
            mask_indices: [B, N] True 表示被 mask 的位置
        """
        B, N = x.shape
        if N != self.num_otus:
            raise ValueError(f"输入特征数 {N} 与模型定义 {self.num_otus} 不匹配")

        # --- 1. Value + Identity Embedding ---
        if torch.is_floating_point(x):
            raise ValueError("TaxaAttentionEncoder expects bin IDs (LongTensor), got float tensor.")
        x = x.long()
        val_emb = self.val_embedding(x)  # [B, N, H]
        id_emb = self.id_embedding.unsqueeze(0).expand(B, -1, -1)
        scale = self.feature_scale.unsqueeze(0)

        if mask_indices is not None:
            if mask_indices.shape != (B, N):
                raise ValueError(f"mask_indices shape {mask_indices.shape} does not match input {B}x{N}")
            mask_bool = mask_indices.to(device=val_emb.device).bool()
            if mask_bool.any():
                mask_token = self.mask_token.expand(B, N, -1)
                val_emb = torch.where(mask_bool.unsqueeze(-1), mask_token, val_emb)

        x_seq = val_emb * scale + id_emb

        # --- 2. 拼接 CLS ---
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat((cls_tokens, x_seq), dim=1) # [B, N+1, H]

        # --- 3. Transformer 交互 ---
        attn_maps = []
        for layer in self.layers:
            x_seq, attn = layer(x_seq, return_attn=return_attn)
            if return_attn:
                attn_maps.append(attn)

        x_seq = self.norm(x_seq) # Backbone Output: [B, N+1, H]

        # --- 4. 任务分流 (Task Routing) ---

        # 提取 CLS 特征 (代表整个群落)
        cls_feat = x_seq[:, 0, :]

        out = None
        if mode == 'cls':
            # 任务 1: 疾病分类
            out = self.classifier_head(cls_feat)

        elif mode == 'embed':
            # 任务 2: 多模态对齐 (CLIP style)
            # 必须做 L2 Normalization，否则对比学习无法收敛
            proj = self.alignment_head(cls_feat)
            out = F.normalize(proj, p=2, dim=1)

        elif mode == 'backbone_seq':
            # 返回序列特征 (去除 CLS)
            out = x_seq[:, 1:, :]

        else:
            # 仅提取特征 (例如用于 t-SNE)
            out = cls_feat

        # --- 5. 组装返回结果 ---
        results = [out]

        if return_attn:
            results.append(attn_maps)

        if return_node_emb and mode != 'backbone_seq':
            # 返回除 CLS 外的所有菌特征 [B, N, H]
            node_embs = x_seq[:, 1:, :]
            results.append(node_embs)

        if len(results) == 1:
            return results[0]
        return tuple(results)
