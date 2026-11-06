#!/usr/bin/env python3
import copy, math, time, json, pathlib, sys, torch
import numpy as np
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR
from typing import Dict, Any, Optional, Union
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist

from gutclip.utils.ablation import gate_condition_inputs, get_ablation_settings


def build_cosine_schedule_with_warmup(
    optimizer,
    num_training_steps: int,
    num_warmup_steps: int = 0,
    min_lr_ratio: float = 0.02,
):
    """Cosine decay with linear warmup, floored at (min_lr_ratio * initial_lr)."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return min_lr_ratio + (1 - min_lr_ratio) * (current_step / max(1, num_warmup_steps))
        progress = (current_step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
    return LambdaLR(optimizer, lr_lambda)


class TreeDiffusionTrainer:
    """Trainer with AMP, cosine LR, optional EMA. DDP-friendly & presence-shape safe."""

    # -------------------- init -----------------------
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        optimizer: torch.optim.Optimizer,
        *,
        epochs: int,
        betas: torch.Tensor,
        cfg: Dict[str, Any],
        mae_encoder: Optional[torch.nn.Module] = None,
        mae_decoder: Optional[torch.nn.Module] = None,
        mae_bin_edges: Optional[torch.Tensor] = None,
        mae_scale_factor: float = 1.0,
        device: Optional[Union[torch.device, str]] = None,
    ) -> None:
        # DDP roles
        self.rank  = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.is_main = (self.rank == 0)

        # Keep wrapper & raw model access
        self.model = model
        self.opt = optimizer
        self.device = device
        self.epochs = epochs
        self.cfg = cfg
        self.ablation_settings = get_ablation_settings(cfg)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.length_train_loader = len(train_loader)
        self.length_val_loader = len(val_loader) if val_loader is not None else 0

        # ---- training cfg ----
        train_cfg = cfg.get("train", {})
        self.cond_dropout_prob = float(train_cfg.get("cond_dropout_prob", 0.0))
        self.sample_eval_interval = int(train_cfg.get("sample_eval_interval", 0))  # 0=off
        self.sample_eval_steps = int(train_cfg.get("sample_eval_steps", 20))

        model_cfg = cfg.get("model", {})
        if hasattr(model_cfg, "get"):
            self.model_type = model_cfg.get("type", None)
        else:
            self.model_type = getattr(model_cfg, "type", None)
        self.use_dit = self.model_type == "xmeta_dit"
        if not self.use_dit:
            raise ValueError("TreeDiffusionTrainer now only supports XMetaDiT (model.type == 'xmeta_dit').")
        self.mae_encoder = mae_encoder
        self.mae_decoder = mae_decoder
        self.mae_scale_factor = float(mae_scale_factor or 1.0)
        self.use_ldm = self.mae_encoder is not None

        if self.mae_encoder is not None:
            self.mae_encoder.to(device)
            self.mae_encoder.eval()
            for p in self.mae_encoder.parameters():
                p.requires_grad_(False)
        if self.mae_decoder is not None:
            self.mae_decoder.to(device)
            self.mae_decoder.eval()
            for p in self.mae_decoder.parameters():
                p.requires_grad_(False)
        if mae_bin_edges is not None:
            if not torch.is_tensor(mae_bin_edges):
                mae_bin_edges = torch.tensor(mae_bin_edges, dtype=torch.float32)
            self.mae_bin_edges = mae_bin_edges.to(device)
        else:
            self.mae_bin_edges = None

        # 预测模式：支持 eps（噪声）或 sample/x0（直接预测信号）
        self.prediction_type = train_cfg.get("prediction_type", "sample").lower()
        if self.prediction_type in {"x0"}:
            self.prediction_type = "sample"
        if self.prediction_type not in {"eps", "sample"}:
            raise ValueError(f"TreeDiffusionTrainer 仅支持 prediction_type in ['eps', 'sample']，收到 {self.prediction_type}")

        # ---- AMP ----
        self.use_amp = train_cfg.get("amp", True)
        self.scaler = GradScaler(enabled=self.use_amp)

        # ---- LR scheduler ----
        min_lr_ratio = train_cfg.get("min_lr_ratio", 0.05)
        warmup_ratio = train_cfg.get("warmup_ratio", 0.2)
        initial_lr = self.opt.param_groups[0]['lr']
        if self.is_main:
            print(f"[INFO] 初始lr: {initial_lr} | min_lr_ratio: {min_lr_ratio} -> floor: {initial_lr*min_lr_ratio}")

        total_steps = self.length_train_loader * epochs
        warmup_steps = int(warmup_ratio * total_steps)
        if self.is_main:
            print(f"[INFO] 总步数: {total_steps} | warmup步数: {warmup_steps}")

        self.scheduler = build_cosine_schedule_with_warmup(
            optimizer=self.opt,
            num_training_steps=total_steps,
            num_warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio
        )

        # ---- optional EMA ----
        self.use_ema = train_cfg.get("use_ema", False)
        self.ema_decay = train_cfg.get("ema_decay", 0.9999)
        if self.use_ema:
            base = self._unwrap(self.model)
            self.ema_model = copy.deepcopy(base).to(device).eval()
        else:
            self.ema_model = None

        # ---- ckpt dir ----
        # 优先使用配置文件中的output_dir，否则使用默认路径
        output_dir = cfg.get("output_dir", "checkpoints/tree_diffusion")
        self.ckpt_dir = pathlib.Path(output_dir)
        if self.is_main:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] 检查点保存目录: {self.ckpt_dir}")

        # ---- grad clip ----
        self.max_grad_norm = self.cfg.get("max_grad_norm", 0.5)

        # ---- aux losses ----
        # 兼容命名：优先 aux_cls_loss_weight，其次 aux_ce_weight
        self.aux_ce_weight = float(train_cfg.get("aux_cls_loss_weight", train_cfg.get("aux_ce_weight", 0.0)))
        if self.aux_ce_weight > 0 and self.mae_decoder is None:
            raise ValueError("aux_ce_weight>0 需要提供 mae_decoder 以计算分类 logits。")
        if self.aux_ce_weight > 0:
            if self.mae_bin_edges is None:
                raise ValueError("aux_ce_weight>0 需要 mae_bin_edges 以定义类别数。")
            num_bins = int(self.mae_bin_edges.numel() - 1)
            # 类别权重：抑制 Bin0（零膨胀），其余保持 1.0
            w0 = float(train_cfg.get("ce_class_weight_zero", 0.1))
            class_weights = torch.ones(num_bins + 1, device=self.device)
            class_weights[0] = w0
            self.ce_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, reduction='none')
            self.ce_class_weights = class_weights
        else:
            self.ce_loss_fn = None
            self.ce_class_weights = None

        # ---- best trackers ----
        self.best_loss = float('inf')
        self.best_ckpt_path = None

        # ---- diffusion schedule consts ----
        self.betas = betas.to(device)
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
        self.alpha_t = torch.sqrt(self.alphas_cumprod)
        self.sigma_t = torch.sqrt(1.0 - self.alphas_cumprod)

        # ---- simple SNR weighting ----
        self.gamma_min_snr = train_cfg.get("gamma_min_snr", 6.0)

        # ---- preview options ----
        self.preview_k = int(cfg.get("preview_k", train_cfg.get("preview_k", 5)))

        # ---- TB ---- (only rank0)
        self.tb_writer = None
        # ---- debug options ----
        self.debug_unused_params = bool(cfg.get("debug_unused_params", False))
        self.debug_interval = int(cfg.get("debug_interval", 500))
        self.debug_list_topk = int(cfg.get("debug_list_topk", 20))
        if self.is_main:
            experiment_name = cfg.get("experiment_name", "tree_diffusion")
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            self.tb_log_dir = f"runs/{experiment_name}_{timestamp}"
            self.tb_writer = SummaryWriter(self.tb_log_dir)
            print(f"[INFO] TensorBoard: {self.tb_log_dir}")
            if self.ablation_settings.get("enable", False):
                print(f"[INFO] Ablation: {self.ablation_settings}")
            self._log_experiment_config()

    # ------------------ helpers ----------------------
    def _unwrap(self, m: torch.nn.Module) -> torch.nn.Module:
        return m.module if hasattr(m, "module") else m

    def _tb_add_scalar(self, tag, scalar_value, step):
        if self.is_main and self.tb_writer is not None:
            self.tb_writer.add_scalar(tag, scalar_value, step)

    def _tb_add_text(self, tag, text, step):
        if self.is_main and self.tb_writer is not None:
            self.tb_writer.add_text(tag, text, step)

    # ---------------------- EMA ----------------------
    def _step_ema(self):
        if not self.use_ema: return
        with torch.no_grad():
            ema_params = list(self.ema_model.parameters())
            online_params = list(self._unwrap(self.model).parameters())
            for p_ema, p in zip(ema_params, online_params):
                p_ema.data.mul_(self.ema_decay).add_(p.data, alpha=1 - self.ema_decay)

    # ----------------- conversions -------------------
    def _v_from_eps_x0(self, eps: torch.Tensor, x0: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return alpha * eps - sigma * x0

    def _pearson_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """1 - Pearson on log1p values; supports optional mask (e.g., missing region)."""
        if mask is not None:
            if mask.dim() == 2 and pred.dim() == 3:
                mask = mask.unsqueeze(-1)
            m = mask.to(pred.dtype)
            if m.sum() < 3:
                return pred.new_tensor(0.0)
            pred = pred * m
            target = target * m
        x = torch.log1p(pred)
        y = torch.log1p(target)
        x = x - x.mean()
        y = y - y.mean()
        x_std = x.std(unbiased=False) + 1e-6
        y_std = y.std(unbiased=False) + 1e-6
        corr = (x * y).mean() / (x_std * y_std)
        return 1.0 - corr

    def _predict_x0_from_output(self, model_out: torch.Tensor, x_t: torch.Tensor, alpha_t: torch.Tensor, sigma_t: torch.Tensor) -> torch.Tensor:
        """统一从模型输出恢复 x0。eps 模式用公式反推，sample 模式直接返回。"""
        if self.prediction_type == "eps":
            return (x_t - sigma_t * model_out) / (alpha_t + 1e-12)
        x0_pred = model_out
        if not self.model.training:
            limit = 6.0 * self.mae_scale_factor
            x0_pred = x0_pred.clamp(-limit, limit)
        return x0_pred

    def _predict_eps_from_output(self, model_out: torch.Tensor, x_t: torch.Tensor, alpha_t: torch.Tensor, sigma_t: torch.Tensor) -> torch.Tensor:
        """统一从模型输出恢复 eps。sample 模式需要从 x0 反推 eps。"""
        if self.prediction_type == "eps":
            return model_out
        return (x_t - alpha_t * model_out) / (sigma_t + 1e-12)

    # ------------------- losses ----------------------
    def _compute_weighted_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask_missing: Optional[torch.Tensor],
        mask_weight: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Global weighted MSE:
        - default weight=1 for known regions
        - masked positions use collate-provided weights (e.g., 5.0) to emphasize biomarker slots
        """
        global_weight = torch.ones_like(target, dtype=target.dtype)
        if mask_weight is not None and mask_missing is not None:
            if mask_weight.dim() == 2 and target.dim() == 3:
                w_expanded = mask_weight.unsqueeze(-1)
                m_expanded = mask_missing.unsqueeze(-1)
            else:
                w_expanded = mask_weight
                m_expanded = mask_missing
            global_weight = torch.where(m_expanded, w_expanded.to(target.dtype), global_weight)
        loss = ((pred - target) ** 2 * global_weight).mean()
        return loss

    def _prepare_dit_inputs(self, batch):
        """
        Pure latent diffusion inputs for DiT with masked-known conditioning.
        Returns: x0 (B, num_otus, hidden_dim),
                 known_latent (B, num_otus, hidden_dim),
                 mask_missing (B, num_otus),
                 mask_weight (B, num_otus),
                 dna_batch, dna_pad_mask, batch_size, otu_bins, cond_drop_mask
        """
        dna_batch = getattr(batch, "dna_batch", getattr(batch, "dna", None))
        dna_pad_mask = getattr(batch, "dna_pad_mask", None)
        if dna_batch is None or dna_pad_mask is None:
            raise ValueError("XMetaDiT requires batch.dna_batch/dna and batch.dna_pad_mask.")
        # collate uses True=valid; ChunkAggregator expects True=padding
        if dna_pad_mask.dtype == torch.bool:
            dna_pad_mask = ~dna_pad_mask

        if self.use_ldm:
            if not hasattr(batch, "otu_abundance"):
                raise ValueError("Latent Diffusion requires 'otu_abundance' in batch.")
            otu_abun = batch.otu_abundance
            mask_missing = getattr(batch, "mask_missing", None)
            mask_weight = getattr(batch, "mask_weight", None)
            if mask_missing is None:
                raise ValueError("Latent Diffusion requires 'mask_missing' in batch.")
            batch_size = otu_abun.size(0)
            bins = self._bin_otu_abundance(otu_abun).long()
            with torch.no_grad():
                latent = self.mae_encoder(bins, mode="backbone_seq")  # (B, num_otus, hidden_dim)
        if self.mae_scale_factor != 1.0:
            latent = latent * self.mae_scale_factor
        # shared CFG mask for dna_vec & known_latent
        cond_drop_mask = None
        if self.cond_dropout_prob > 0:
            cond_drop_mask = torch.rand(batch_size, device=latent.device) < self.cond_dropout_prob

        known_latent = None
        abun_known = getattr(batch, "abun_known", None)
        if abun_known is None and mask_missing is not None and hasattr(batch, "otu_abundance"):
            abun_known = batch.otu_abundance * (~mask_missing)
        if abun_known is not None:
            known_latent = self._encode_mae_latent(abun_known, mask_missing)
            if cond_drop_mask is not None and cond_drop_mask.any():
                known_latent = known_latent.clone()
                known_latent[cond_drop_mask] = 0.0
        x0 = latent
        return x0, known_latent, mask_missing, mask_weight, dna_batch, dna_pad_mask, batch_size, bins, cond_drop_mask

    def _bin_otu_abundance(self, otu_abundance: torch.Tensor) -> torch.Tensor:
        if self.mae_bin_edges is None:
            raise ValueError("Latent Diffusion requires mae_bin_edges.")
        if otu_abundance.dim() != 2:
            raise ValueError(f"otu_abundance must be 2D (B,N), got {otu_abundance.shape}")
        edges = self.mae_bin_edges.to(device=otu_abundance.device, dtype=otu_abundance.dtype)
        bins = torch.zeros_like(otu_abundance, dtype=torch.long)
        mask = otu_abundance > 1e-6
        if mask.any():
            vals = otu_abundance[mask]
            num_bins = edges.numel() - 1
            idx = torch.bucketize(vals, edges, right=True)
            idx = idx.clamp(min=1, max=num_bins)
            bins[mask] = idx.to(bins.dtype)
        return bins

    def _encode_mae_latent(self, otu_abundance: torch.Tensor, mask_indices: torch.Tensor = None) -> torch.Tensor:
        if self.mae_encoder is None:
            raise ValueError("MAE encoder is not set for latent diffusion.")
        bins = self._bin_otu_abundance(otu_abundance)
        with torch.no_grad():
            latent = self.mae_encoder(bins, mask_indices=mask_indices, mode="backbone_seq")
        if self.mae_scale_factor != 1.0:
            latent = latent * self.mae_scale_factor
        return latent

    # ---------------- debug helpers -------------------
    def _debug_log_unused_params(self, tag: str, max_list: int = None):
        """Log names of parameters that did not receive gradients in this step (main rank only)."""
        if not self.is_main:
            return
        if max_list is None:
            max_list = self.debug_list_topk
        raw = self._unwrap(self.model)
        unused = []
        total = 0
        for name, p in raw.named_parameters():
            if not p.requires_grad:
                continue
            total += 1
            if p.grad is None:
                unused.append(name)
        if unused:
            head = ", ".join(unused[:max_list])
            more = "" if len(unused) <= max_list else f" (+{len(unused)-max_list} more)"
            print(f"[DEBUG][UnusedParams][{tag}] {len(unused)}/{total} no-grad: {head}{more}")
        else:
            print(f"[DEBUG][UnusedParams][{tag}] all {total} params received grads")

    # -------------------- train ----------------------
    def fit(self, start_epoch: int = 0):
        self.model.to(self.device)
        if start_epoch < 0:
            start_epoch = 0
        if start_epoch >= self.epochs:
            if self.is_main:
                print(f"[INFO] start_epoch({start_epoch}) >= epochs({self.epochs}), skip training.")
            return
        global_step = start_epoch * self.length_train_loader

        # 控制 tqdm：仅主进程且未显式关闭时启用；日志文件/后台运行时彻底关闭
        disable_tqdm = (
            self.cfg.get("disable_tqdm", False)
            or (not self.is_main)
            or (not sys.stdout.isatty())
            or (not sys.stderr.isatty())
        )

        for epoch in range(start_epoch, self.epochs):
            self.current_epoch = epoch
            self.model.train()

            log_line = tqdm.write

            if self.is_main and disable_tqdm:
                current_lr = self.opt.param_groups[0]['lr']
                print(f"[INFO] Epoch {epoch:03d} start | steps={self.length_train_loader} lr={current_lr:.2e}")
                log_line = print

            if disable_tqdm:
                bar = self.train_loader
            else:
                bar = tqdm(
                    self.train_loader,
                    desc=f"Epoch {epoch}",
                    dynamic_ncols=True,
                    disable=False,
                    leave=False,
                    mininterval=self.cfg.get("tqdm_mininterval", 30.0),
                )

            running_total = 0.0
            running_loss_main = 0.0
            running_w_main = 0.0
            running_snr = 0.0
            mask_logged = False

            for i, batch in enumerate(bar):
                batch = batch.to(self.device, non_blocking=True)

                with autocast(enabled=self.use_amp):
                    x0, known_latent, mask_missing, mask_weight, dna_batch, dna_pad_mask, batch_size, otu_bins, cond_drop_mask = self._prepare_dit_inputs(batch)
                    t = torch.randint(0, len(self.betas), (batch_size,), device=self.device)
                    # keep diffusion coeffs in the same dtype as latents to avoid Half/Double matmul mismatches under AMP
                    alpha_t = self.alpha_t[t].view(batch_size, 1, 1).type_as(x0)
                    sigma_t = self.sigma_t[t].view(batch_size, 1, 1).type_as(x0)
                    noise = torch.randn_like(x0)
                    xt = alpha_t * x0 + sigma_t * noise
                    snr = (alpha_t * alpha_t) / (sigma_t * sigma_t + 1e-12)
                    snr_mean = snr.mean().item()

                    meta_ids = getattr(batch, "meta_id", None)
                    model_known_latent, model_mask_missing, model_meta_ids = gate_condition_inputs(
                        known_latent=known_latent,
                        mask_missing=mask_missing,
                        meta_ids=meta_ids,
                        settings=self.ablation_settings,
                    )
                    model_out = self.model(
                        xt,
                        t,
                        dna_batch,
                        dna_pad_mask,
                        known_latent=model_known_latent,
                        mask_missing=model_mask_missing,
                        meta=model_meta_ids,
                        cond_drop_mask=cond_drop_mask,
                        use_dna_condition=self.ablation_settings.get("use_dna", True),
                        use_metadata_condition=self.ablation_settings.get("use_metadata", True),
                    ).float()
                    x0_hat = self._predict_x0_from_output(model_out, xt, alpha_t, sigma_t)
                    eps_hat = self._predict_eps_from_output(model_out, xt, alpha_t, sigma_t)

                    target = noise if self.prediction_type == "eps" else x0
                    loss_main = self._compute_weighted_loss(model_out if self.prediction_type == "eps" else x0_hat, target, mask_missing, mask_weight)
                    loss = loss_main
                    pearson_loss = None
                    if self.aux_ce_weight > 0:
                        # logits from frozen decoder; gradients flow to model_out/x0_pred
                        # decoder 输入做数值保护，避免极值破坏 logits；梯度仍回传到 x0_hat
                        z_for_dec = (x0_hat / self.mae_scale_factor).clamp(-20.0, 20.0)
                        logits = self.mae_decoder(z_for_dec)
                        # logits: (B,N,num_bins+1) -> (B,num_bins+1,N) for CE
                        ce_raw = self.ce_loss_fn(logits.permute(0, 2, 1), otu_bins)
                        if mask_missing is not None or mask_weight is not None:
                            weight = None
                            if mask_missing is not None:
                                weight = mask_missing.float()
                            if mask_weight is not None:
                                mw = mask_weight
                                if mw.dim() == 2 and ce_raw.dim() == 3:
                                    mw = mw.unsqueeze(-1)
                                weight = mw if weight is None else weight * mw
                            ce_loss = (ce_raw * weight).sum() / weight.sum().clamp_min(1.0)
                        else:
                            ce_loss = ce_raw.mean()
                        loss = loss + self.aux_ce_weight * ce_loss
                    else:
                        ce_loss = None
                    if self.is_main and (i % 100 == 0):
                        msg = f"[MAIN] step={global_step} loss_main={loss_main.item():.4f}"
                        if ce_loss is not None:
                            msg += f" | CE={ce_loss.item():.4f}"
                        print(msg)
                    with torch.no_grad():
                        v_pred = self._v_from_eps_x0(eps_hat, x0_hat, alpha_t, sigma_t)
                        if self.is_main and not mask_logged and mask_missing is not None:
                            mm_mean = mask_missing.float().mean().item()
                            self._tb_add_scalar('Train/MaskMissing_Mean', mm_mean, epoch)
                            if mask_weight is not None:
                                self._tb_add_scalar('Train/MaskWeight_Mean', mask_weight.float().mean().item(), epoch)
                            # masked mean/std of x0 and x0_hat to catch collapse
                            miss = mask_missing.bool()
                            if miss.any():
                                self._tb_add_scalar('Debug/Masked_Target_Mean', x0[miss].mean().item(), epoch)
                                self._tb_add_scalar('Debug/Masked_Target_Std', x0[miss].std().item(), epoch)
                                self._tb_add_scalar('Debug/Masked_X0Hat_Mean', x0_hat[miss].mean().item(), epoch)
                                self._tb_add_scalar('Debug/Masked_X0Hat_Std', x0_hat[miss].std().item(), epoch)
                            mask_logged = True
                    if not torch.isfinite(loss).item():
                        if self.is_main:
                            v_finite = torch.isfinite(v_pred).float().mean().item()
                            print(f"[WARN] 非有限loss，跳过该batch | epoch={epoch} iter={i} loss_finite=False v_pred_finite={v_finite:.3f}")
                        self.opt.zero_grad(set_to_none=True)
                        continue
                    weight_mean = 1.0
                    if mask_weight is not None and mask_missing is not None:
                        mw = mask_weight.float()
                        mm = mask_missing
                        if mw.dim() == 2 and mm.dim() == 2:
                            if mm.any():
                                weight_mean = mw[mm].mean().item()
                    running_total += loss.item()
                    running_loss_main += loss_main.item()
                    running_w_main += weight_mean
                    running_snr += snr_mean

                self.scaler.scale(loss).backward()

                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self._unwrap(self.model).parameters(), self.max_grad_norm)

                if self.is_main and i % self.cfg.get("tb_log_interval", 1000) == 0:
                    total_norm = 0.0
                    for p in self._unwrap(self.model).parameters():
                        if p.grad is not None:
                            pn = p.grad.data.norm(2)
                            total_norm += pn.item() ** 2
                    total_norm = total_norm ** 0.5
                    self._tb_add_scalar('Training/Gradient_Norm', total_norm, global_step)
                    if total_norm > 10.0:
                        print(f"[WARN] 梯度范数过高: {total_norm:.2f} at step {global_step}")
                    progress_bar = (epoch * self.length_train_loader + i) / (self.epochs * self.length_train_loader)
                    self._tb_add_scalar('Training/Progress', progress_bar, global_step)

                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)

                self.scheduler.step()
                self._step_ema()

                global_step += 1

                # debug: log unused parameters occasionally
                if self.debug_unused_params:
                    if (global_step < 5) or (self.debug_interval > 0 and (global_step % self.debug_interval == 0)):
                        self._debug_log_unused_params(tag=f"epoch{epoch}_iter{i}")

                if self.is_main and not disable_tqdm:
                    bar.set_postfix(
                        loss=f"{loss.item():.4f}",
                        loss_main=f"{running_loss_main/(i+1):.4f}",
                        w=f"{running_w_main/(i+1):.2f}",
                        snr=f"{running_snr/(i+1):.2f}",
                        lr=f"{self.opt.param_groups[0]['lr']:.2e}"
                    )

            # epoch averages (train)
            avg_loss = running_total / self.length_train_loader
            avg_loss_main = running_loss_main / self.length_train_loader

            if self.is_main:
                avg_w_main = running_w_main / max(1, self.length_train_loader)
                avg_snr = running_snr / max(1, self.length_train_loader)
                log_line(f"[Epoch {epoch:03d}] train: mean_loss={avg_loss:.5f} loss_main={avg_loss_main:.5f} w_main={avg_w_main:.3f} snr={avg_snr:.2f}")
                self._tb_add_scalar('Train/Loss_Total', avg_loss, epoch)
                self._tb_add_scalar('Train/Loss_Main', avg_loss_main, epoch)
                self._tb_add_scalar('Train/Weight_Mean', avg_w_main, epoch)
                self._tb_add_scalar('Train/SNR_Mean', avg_snr, epoch)

            # -------- validation --------
            val_results = None
            if self.val_loader is not None:
                val_batches = int(self.cfg.get("val_num_batches", 20))
                val_results = self.evaluate_noise_matching_gate(loader=self.val_loader, num_batches=val_batches)

                # only main logs (numbers已做all_reduce聚合)
                if self.is_main:
                    self._tb_add_scalar('Val/V_MSE', 0.0 if math.isnan(val_results["v_mse"]) else val_results["v_mse"], epoch)
                    log_line(f"[Epoch {epoch:03d}] val: V_MSE={val_results['v_mse']:.4f}")

            # -------- real sampling eval every few epochs --------
            if self.is_main and self.sample_eval_interval > 0 and (epoch % self.sample_eval_interval == 0):
                try:
                    samp = self._eval_inpaint_sampling(num_steps=self.sample_eval_steps, max_samples=8)
                    if samp is not None:
                        self._tb_add_scalar('SampleEval/RMSE', samp['rmse'], epoch)
                        self._tb_add_scalar('SampleEval/Pearson', samp['pearson'], epoch)
                        log_line(f"[SampleEval] epoch={epoch} rmse={samp['rmse']:.4f} pearson={samp['pearson']:.4f} n={samp['count']}")
                except Exception as e:
                    log_line(f"[SampleEval] failed: {e}")

            # -------- checkpointing --------
            if self.is_main:
                self._save_ckpt(epoch, avg_loss)

        if self.is_main:
            print("\n" + "="*60)
            print("训练结束，开始最终评估 (用 val_loader 如有) ...")
        _ = self.evaluate_training_stage()
        if self.is_main:
            print("="*60 + "\n")
        self.close()

    # ----------------- checkpoints -------------------
    def _save_ckpt(self, epoch: int, loss: float):
        """Save latest every N epochs and track best by train loss."""
        raw = self._unwrap(self.model)
        obj = {
            "epoch": epoch + 1,
            "model": raw.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "loss": loss,
            "cfg": self.cfg,
            "best_loss": self.best_loss,
        }
        if self.use_ema and self.ema_model is not None:
            obj["ema"] = self.ema_model.state_dict()
        if hasattr(self, "scaler") and self.scaler is not None:
            obj["scaler"] = self.scaler.state_dict()

        timestamp = time.strftime('%Y%m%d_%H%M%S')

        # 始终保存 latest 以便随时恢复；周期性快照通过 save_epoch_interval 控制
        latest_path = self.ckpt_dir / "latest.pt"
        torch.save(obj, latest_path)
        (self.ckpt_dir / "latest.json").write_text(json.dumps({"path": str(latest_path)}))
        if hasattr(self, 'last_saved_loss'):
            self.last_saved_loss = loss
        if self.is_main:
            print(f"[INFO] 保存latest.pt (epoch {epoch+1}, loss: {loss:.4f})")

        save_interval = self.cfg.get("save_epoch_interval", 10)
        if (epoch + 1) % save_interval == 0:
            snapshot_path = self.ckpt_dir / f"checkpoint_ep{epoch+1:04d}.pt"
            torch.save(obj, snapshot_path)
            if self.is_main:
                print(f"[INFO] 保存周期快照: {snapshot_path.name}")

        if loss < self.best_loss:
            if self.best_ckpt_path and self.best_ckpt_path.exists():
                self.best_ckpt_path.unlink(missing_ok=True)
                print(f"[INFO] 删除旧的best: {self.best_ckpt_path.name}")
            best_path = self.ckpt_dir / f"best_{timestamp}_loss{loss:.4f}.pt"
            torch.save(obj, best_path)
            self.best_ckpt_path = best_path
            self.best_loss = loss
            print(f"[✓] 新 best: {best_path.name} (loss={loss:.4f})")
            self._tb_add_scalar('Model/Best_Loss', loss, epoch)
            self._tb_add_text('Model/Best_Checkpoint', str(best_path), epoch)

    def load_checkpoint(self, path: Union[str, pathlib.Path]) -> int:
        """Load model/optimizer/scheduler (and scaler/EMA) states; return start_epoch."""
        ckpt_path = pathlib.Path(path)
        checkpoint = torch.load(ckpt_path, map_location="cpu")

        self._unwrap(self.model).load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            self.opt.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.use_ema and self.ema_model is not None and "ema" in checkpoint:
            self.ema_model.load_state_dict(checkpoint["ema"])
        if hasattr(self, "scaler") and self.scaler is not None and "scaler" in checkpoint:
            try:
                self.scaler.load_state_dict(checkpoint["scaler"])
            except Exception as e:
                if self.is_main:
                    print(f"[WARN] 未能恢复GradScaler: {e}")

        # restore best trackers if available
        self.best_loss = checkpoint.get("best_loss", self.best_loss)

        start_epoch = int(checkpoint.get("epoch", 0))
        if self.is_main:
            print(f"[INFO] 恢复训练: {ckpt_path} | start_epoch={start_epoch}")
        return start_epoch

    # ---------------- logging ------------------------
    def _log_experiment_config(self):
        config_text = f"""
            实验配置:
            - 模型: XMetaDiT
            - 预测头: {self.prediction_type}
            - 训练轮数: {self.epochs}
            - 设备: {self.device}
            - 使用验证集: {self.val_loader is not None}
            - world: {self.world}, rank: {self.rank}
            """
        self._tb_add_text('Experiment/Config', config_text, 0)
        if self.is_main:
            print("[INFO] 实验配置已记录到TensorBoard")

    def close(self):
        if self.is_main and hasattr(self, 'tb_writer') and self.tb_writer is not None:
            self.tb_writer.close()
            print("[INFO] TensorBoard writer已关闭")

    # --------------- Spearman (eval only) ------------
    def _spearman_rho(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Spearman ρ，仅在 evaluate 时调用。返回标量 Tensor（batch 平均）。"""
        a2 = a.view(a.size(0), -1).float()
        b2 = b.view(b.size(0), -1).float()
        ar = a2.argsort(dim=1).argsort(dim=1).float()
        br = b2.argsort(dim=1).argsort(dim=1).float()

        # 计算中心化后的排名
        ar_centered = ar - ar.mean(dim=1, keepdim=True)
        br_centered = br - br.mean(dim=1, keepdim=True)

        # 计算Spearman相关系数
        numerator = (ar_centered * br_centered).sum(dim=1)
        denominator = torch.sqrt((ar_centered ** 2).sum(dim=1) * (br_centered ** 2).sum(dim=1) + 1e-12)
        rho = numerator / denominator  # per-sample rho
        return rho.mean()

    # ----------------- evaluations -------------------
    @torch.no_grad()
    def evaluate_noise_matching_gate(self, loader: Optional[torch.utils.data.DataLoader] = None, num_batches: int = 20) -> Dict[str, float]:
        """评估噪声/方向匹配 + Spearman。默认优先用 val_loader，其次 train_loader。
           DDP: 结果做 all_reduce 聚合后返回（仅 main 打日志）。
        """
        self.model.eval()
        loader = loader or self.val_loader or self.train_loader

        # running sums (for proper all_reduce)
        total_v_mse = torch.tensor(0.0, device=self.device)
        count_v = torch.tensor(0.0, device=self.device)

        it = iter(loader)
        for i in range(num_batches):
            try:
                batch = next(it)
            except StopIteration:
                break
            batch = batch.to(self.device, non_blocking=True)

            x0, known_latent, mask_missing, _, dna_batch, dna_pad_mask, B, _, cond_drop_mask = self._prepare_dit_inputs(batch)
            t = torch.randint(0, len(self.betas), (B,), device=self.device)
            alpha_t = self.alpha_t[t].view(B, 1, 1).type_as(x0)
            sigma_t = self.sigma_t[t].view(B, 1, 1).type_as(x0)

            noise = torch.randn_like(x0)
            xt = alpha_t * x0 + sigma_t * noise
            meta_ids = getattr(batch, "meta_id", None)
            model_known_latent, model_mask_missing, model_meta_ids = gate_condition_inputs(
                known_latent=known_latent,
                mask_missing=mask_missing,
                meta_ids=meta_ids,
                settings=self.ablation_settings,
            )
            model_out = self.model(
                xt,
                t,
                dna_batch,
                dna_pad_mask,
                known_latent=model_known_latent,
                mask_missing=model_mask_missing,
                meta=model_meta_ids,
                cond_drop_mask=cond_drop_mask,
                use_dna_condition=self.ablation_settings.get("use_dna", True),
                use_metadata_condition=self.ablation_settings.get("use_metadata", True),
            ).float()
            x0_hat = self._predict_x0_from_output(model_out, xt, alpha_t, sigma_t)

            if self.prediction_type == "eps":
                metric_pred = self._v_from_eps_x0(model_out, x0, alpha_t, sigma_t)
                metric_true = self._v_from_eps_x0(noise, x0, alpha_t, sigma_t).float()
            else:
                metric_pred = x0_hat
                metric_true = x0

            v_mse = F.mse_loss(metric_pred, metric_true)
            total_v_mse += v_mse
            count_v += 1

        # ---- all_reduce sums ----
        if dist.is_initialized():
            for t in [total_v_mse, count_v]:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)

        # ---- finalize averages ----
        def safe_div(num, den):
            return (num / den).item() if den.item() > 0 else float('nan')

        avg_v_mse = safe_div(total_v_mse, count_v)
        v_mse_passed = (avg_v_mse <= 0.05) if not math.isnan(avg_v_mse) else False
        overall_passed = v_mse_passed

        return {
            "v_mse": avg_v_mse,
            "overall_passed": overall_passed
        }

    def evaluate_training_stage(self) -> Dict[str, Any]:
        if self.is_main:
            print("[INFO] 开始评估 (优先使用 val_loader) ...")

        # only load best on main; broadcast weights to others for consistency
        if self.is_main and self.best_ckpt_path and self.best_ckpt_path.exists():
            print(f"[INFO] 加载最优模型: {self.best_ckpt_path.name}")
            checkpoint = torch.load(self.best_ckpt_path, map_location=self.device)
            self._unwrap(self.model).load_state_dict(checkpoint["model"])
            print(f"[INFO] 最优模型来自 epoch {checkpoint['epoch']}, loss={checkpoint['loss']:.4f}")
        elif self.is_main:
            print("[WARN] 未找到最优模型，使用当前模型权重评估")

        # sync weights to all ranks (optional but nice)
        if dist.is_initialized():
            for p in self._unwrap(self.model).parameters():
                dist.broadcast(p.data, src=0)

        results = self.evaluate_noise_matching_gate(loader=self.val_loader, num_batches=self.cfg.get("val_num_batches", 20))

        # log to TB (main only)
        if self.is_main:
            self._tb_add_scalar('Final/V_MSE',     0.0 if math.isnan(results["v_mse"])     else results["v_mse"], 0)

            print(f"[评估] overall_passed: {'✓' if results['overall_passed'] else '✗'}")
            print(f"  - V-MSE:     {results['v_mse']:.4f} (≤0.05)")

        return {"noise_results": results, "stage1_passed": results["overall_passed"]}

    # --------------- quick sampling eval ------------
    @torch.no_grad()
    def _eval_inpaint_sampling(self, num_steps: int = 20, max_samples: int = 8) -> Optional[Dict[str, float]]:
        """Lightweight DDPM sampling on a small batch to get masked RMSE/Pearson."""
        if self.val_loader is None or self.mae_decoder is None or self.mae_bin_edges is None:
            return None
        # ensure decoder/bin_edges on the correct device up front
        dec_device = next(self.mae_decoder.parameters()).device
        if dec_device != self.device:
            self.mae_decoder.to(self.device)
        self.mae_bin_edges = self.mae_bin_edges.to(self.device)
        try:
            batch = next(iter(self.val_loader))
        except StopIteration:
            return None
        batch = batch.to(self.device, non_blocking=True)
        B = min(batch.dna.size(0), max_samples)

        dna = batch.dna[:B]
        dna_pad_mask = getattr(batch, "dna_pad_mask", None)
        dna_pad_mask = dna_pad_mask[:B].to(self.device) if dna_pad_mask is not None else torch.ones((B, dna.size(1)), device=self.device, dtype=torch.bool)
        meta_ids = getattr(batch, "meta_id", None)
        meta_ids = meta_ids[:B].to(self.device) if meta_ids is not None else None

        mask_missing = batch.mask_missing[:B].to(self.device)
        known_mask = ~mask_missing
        if getattr(batch, "abun_known", None) is not None:
            known_abun = batch.abun_known[:B].to(self.device)
        else:
            known_abun = batch.otu_abundance[:B].to(self.device) * known_mask

        # encode conditioning
        known_latent = self._encode_mae_latent(known_abun, mask_missing)

        # sampling schedule (DDPM deterministic, eta=0)
        steps = torch.linspace(len(self.alphas_cumprod) - 1, 0, steps=num_steps, device=self.device).long()
        x_t = torch.randn((B, known_latent.size(1), known_latent.size(2)), device=self.device)
        for idx, t_int in enumerate(steps):
            t_prev = int(steps[idx + 1].item()) if idx + 1 < steps.numel() else -1
            t_vec = torch.full((B,), int(t_int.item()), device=self.device, dtype=torch.long)
            alpha_bar_t = self.alphas_cumprod[t_int].view(1, 1, 1)
            alpha_bar_prev = self.alphas_cumprod[t_prev].view(1, 1, 1) if t_prev >= 0 else torch.ones_like(alpha_bar_t)

            model_known_latent, model_mask_missing, model_meta_ids = gate_condition_inputs(
                known_latent=known_latent,
                mask_missing=mask_missing,
                meta_ids=meta_ids,
                settings=self.ablation_settings,
            )
            model_out = self.model(
                x_t,
                t_vec,
                dna,
                dna_pad_mask,
                known_latent=model_known_latent,
                mask_missing=model_mask_missing,
                meta=model_meta_ids,
                use_dna_condition=self.ablation_settings.get("use_dna", True),
                use_metadata_condition=self.ablation_settings.get("use_metadata", True),
            ).float()
            alpha_t = torch.sqrt(alpha_bar_t).view(1, 1, 1).to(x_t)
            sigma_t = torch.sqrt(1 - alpha_bar_t).view(1, 1, 1).to(x_t)
            x0_pred = self._predict_x0_from_output(model_out, x_t, alpha_t, sigma_t)
            if self.prediction_type == "sample":
                limit = 6.0 * self.mae_scale_factor
                x0_pred = x0_pred.clamp(-limit, limit)
            pred_noise = self._predict_eps_from_output(model_out, x_t, alpha_t, sigma_t)
            if t_prev >= 0:
                x_t = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1 - alpha_bar_prev) * pred_noise
            else:
                x_t = x0_pred

        latent_final = x_t
        # decode to abundance (bin centers)
        z = latent_final / self.mae_scale_factor
        logits = self.mae_decoder(z)
        pred_bins = logits.argmax(dim=-1)
        edges = self.mae_bin_edges.to(self.device)
        centers = 0.5 * (edges[:-1] + edges[1:])
        values = torch.cat([torch.tensor([0.0], device=self.device), centers])
        pred_abun = values[pred_bins.clamp(0, len(values) - 1)]

        # metrics on masked (unknown) region
        missing = mask_missing
        if missing.sum() == 0:
            return {"rmse": 0.0, "pearson": 0.0, "count": 0}
        rmse = torch.sqrt(((pred_abun - batch.otu_abundance[:B].to(self.device)) ** 2 * missing).sum() / missing.sum()).item()

        pearsons = []
        pred_np = torch.log1p(pred_abun).cpu().numpy()
        tgt_np = torch.log1p(batch.otu_abundance[:B]).cpu().numpy()
        miss_np = missing.cpu().numpy()
        for i in range(B):
            idx = miss_np[i] > 0
            if idx.sum() < 3:
                continue
            p = pred_np[i][idx]
            t = tgt_np[i][idx]
            if np.std(p) < 1e-9 or np.std(t) < 1e-9:
                continue
            pearsons.append(np.corrcoef(t, p)[0, 1])
        pearson = float(np.mean(pearsons)) if pearsons else 0.0
        return {"rmse": rmse, "pearson": pearson, "count": len(pearsons)}
