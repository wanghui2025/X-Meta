"""Conditional profile generation from explicit inputs and complete checkpoints.

The deterministic DDIM loop and soft abundance decoding follow the existing
X-Meta generation implementation. Public inputs/outputs use relative abundance;
conversion to the MAE's training units is explicit.
"""
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from gutclip.diffusion import cosine_beta_schedule, linear_beta_schedule
from gutclip.models import build_model
from gutclip.models.taxa_flat_attn_model import TaxaAttentionEncoder
from gutclip.models.xmeta_mae import XMetaMAE
from gutclip.utils.ablation import gate_condition_inputs, get_ablation_settings

EPS = 1e-12


def residual_closure(predicted, known_abun, mask_missing):
    """Preserve observations and allocate remaining unit mass to missing taxa."""
    predicted = np.asarray(predicted, dtype=np.float64)
    known_abun = np.asarray(known_abun, dtype=np.float64)
    mask_missing = np.asarray(mask_missing, dtype=bool)
    if predicted.ndim != 2 or predicted.shape != known_abun.shape or predicted.shape != mask_missing.shape:
        raise ValueError("predicted, known_abun and mask_missing must have the same 2D shape")
    observed = np.where(mask_missing, 0.0, known_abun)
    missing_pred = np.where(mask_missing, predicted, 0.0)
    if not np.isfinite(observed).all() or not np.isfinite(missing_pred).all():
        raise ValueError("Residual closure requires finite observed abundances and missing predictions")
    if (observed < 0).any():
        raise ValueError("Residual closure requires nonnegative observed abundances")
    tolerance = 1e-6
    known_mass = observed.sum(axis=1, keepdims=True)
    if (known_mass > 1.0 + tolerance).any():
        raise ValueError("Observed abundances exceed total mass 1; cannot preserve them under residual closure")
    remaining = np.maximum(1.0 - known_mass, 0.0)
    missing_pred = np.clip(missing_pred, 0.0, None)
    predicted_mass = missing_pred.sum(axis=1, keepdims=True)
    infeasible = (remaining > tolerance) & (predicted_mass <= 0.0)
    if infeasible.any():
        rows = np.flatnonzero(infeasible[:, 0])[:10].tolist()
        raise ValueError(f"No positive missing prediction to allocate remaining abundance mass in rows {rows}")
    proportions = np.divide(
        missing_pred, predicted_mass, out=np.zeros_like(missing_pred), where=predicted_mass > 0.0,
    )
    return observed + proportions * remaining


def _checkpoint_state(path):
    # Training checkpoints contain config/optimizer objects, not just tensors.
    # Only load checkpoint files from a trusted source.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    cleaned = {}
    for key, value in state.items():
        while key.startswith(("module.", "model.")):
            key = key.split(".", 1)[1]
        if key in cleaned:
            raise ValueError(f"Duplicate checkpoint key after prefix removal: {key}")
        cleaned[key] = value
    return cleaned


def load_models(cfg, ckpt_path, num_otus, device):
    """Strictly restore a complete DiT (including student) and complete MAE."""
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    # The complete DiT state already includes its frozen student. Loading an
    # unrelated student first is unnecessary and may reference an absent file.
    student_cfg = model_cfg.model.get("student", {})
    student_cfg.pop("ckpt", None)
    student_cfg.pop("checkpoint", None)
    dit = build_model(model_cfg).to(device)
    dit.load_state_dict(_checkpoint_state(ckpt_path), strict=True)
    dit.eval()

    ldm = cfg.get("latent_diffusion", {})
    if not ldm.get("enable", False):
        raise ValueError("latent_diffusion.enable must be true")
    edges_array = np.load(ldm.get("bin_edges_path") or cfg.data.bin_edges_path, allow_pickle=False)
    if (edges_array.ndim != 1 or len(edges_array) < 2 or not np.isfinite(edges_array).all()
            or not np.all(np.diff(edges_array) > 0)):
        raise ValueError("Generation requires finite, strictly increasing 1D global bin edges")
    bins = len(edges_array) - 1
    enc_cfg = dict(ldm.get("encoder", {}))
    if int(enc_cfg.get("num_bins", bins)) != bins:
        raise ValueError("MAE num_bins must equal len(bin_edges) - 1")
    encoder = TaxaAttentionEncoder(
        num_otus=num_otus,
        hidden_dim=enc_cfg.get("hidden_dim", 256),
        num_layers=enc_cfg.get("num_layers", 4),
        num_heads=enc_cfg.get("num_heads", 4),
        num_bins=bins,
        dropout_rate=enc_cfg.get("dropout", enc_cfg.get("dropout_rate", 0.2)),
        out_dim=enc_cfg.get("out_dim", 2),
        projection_dim=enc_cfg.get("projection_dim", 768),
    )
    mae = XMetaMAE(encoder, mask_ratio=0.0).to(device)
    mae.load_state_dict(_checkpoint_state(ldm["mae_ckpt"]), strict=True)
    mae.eval()
    for model in (dit, mae):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    scale = float(ldm.get("scale_factor", 1.0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("latent_diffusion.scale_factor must be finite and positive")
    if dit.taxa_dim != encoder.hidden_dim:
        raise ValueError("DiT taxa_dim must equal MAE hidden_dim")
    return dit, mae, torch.as_tensor(edges_array, dtype=torch.float32, device=device), scale


def build_schedule(cfg, device):
    total_steps = int(cfg.get("T", 1000))
    if total_steps < 1:
        raise ValueError("T must be positive")
    schedule = cfg.get("beta_schedule", "linear")
    if schedule == "cosine":
        betas = cosine_beta_schedule(total_steps).to(device)
    elif schedule == "linear":
        betas = linear_beta_schedule(total_steps, cfg.get("beta_start", 1e-4), cfg.get("beta_end", 0.02)).to(device)
    else:
        raise ValueError(f"Unsupported beta_schedule: {schedule}")
    if not torch.all((betas > 0) & (betas < 1)):
        raise ValueError("Diffusion betas must lie strictly between 0 and 1")
    return torch.cumprod(1.0 - betas, dim=0)


def abundance_to_bins(abundance, bin_edges):
    """Use the existing generation tokenizer (positive threshold 1e-9)."""
    bins = torch.zeros_like(abundance, dtype=torch.long)
    positive = abundance > 1e-9
    bins[positive] = torch.bucketize(abundance[positive], bin_edges, right=True).clamp(1, bin_edges.numel() - 1)
    return bins


def encode_abundance(abundance, mae, edges, scale, mask_missing):
    bins = abundance_to_bins(abundance, edges)
    return mae.encoder(bins, mask_indices=mask_missing, mode="backbone_seq") * scale


def decode_latent_to_abun(latent, mae, edges, scale):
    logits = mae.decoder(latent / scale)
    centers = 0.5 * (edges[:-1] + edges[1:])
    values = torch.cat([edges.new_zeros(1), centers])
    if logits.shape[-1] != values.numel():
        raise ValueError("MAE decoder and bin-edge vocabulary sizes do not match")
    return (torch.softmax(logits, dim=-1) * values).sum(dim=-1)


def prediction_type(cfg):
    value = str(cfg.get("train", {}).get("prediction_type", cfg.get("prediction_type", "sample"))).lower()
    if value not in {"eps", "sample", "x0"}:
        raise ValueError("prediction_type must be eps, sample or x0")
    return value


def predict_x0(model_out, x_t, alpha_t, sigma_t, pred_type, scale):
    x0 = (x_t - sigma_t * model_out) / (alpha_t + EPS) if pred_type == "eps" else model_out
    return x0.clamp(-6.0 * scale, 6.0 * scale)


def predict_eps(model_out, x_t, alpha_t, sigma_t, pred_type):
    return model_out if pred_type == "eps" else (x_t - alpha_t * model_out) / (sigma_t + EPS)


def validate_inputs(cfg, known_abundance, mask_missing, dna=None, dna_pad_mask=None, meta_ids=None):
    known = np.asarray(known_abundance, dtype=np.float64)
    mask = np.asarray(mask_missing)
    if known.ndim != 2 or 0 in known.shape or mask.shape != known.shape:
        raise ValueError("known_abundance and mask_missing must have the same nonempty [samples, taxa] shape")
    if not np.isin(mask, [False, True]).all():
        raise ValueError("mask_missing must contain only boolean or 0/1 entries")
    mask = mask.astype(bool)
    # Missing entries are ignored, rather than supplied as known abundance.
    known = np.where(mask, 0.0, known)
    if not np.isfinite(known).all() or (known < 0).any() or (known.sum(1) > 1 + 1e-6).any():
        raise ValueError("Observed abundances must be finite nonnegative proportions with row sums <= 1")
    if ((~mask.any(1)) & (known.sum(1) < 1 - 1e-6)).any():
        raise ValueError("A fully observed row must already have total mass 1")
    settings = get_ablation_settings(cfg)
    batch = known.shape[0]
    input_dim = int(cfg.model.get("student", {}).get("input_dim", 768))
    if settings["use_dna"]:
        if dna is None or dna_pad_mask is None:
            raise ValueError("DNA conditioning requires dna and dna_pad_mask arrays")
        dna = np.asarray(dna, dtype=np.float32)
        pad = np.asarray(dna_pad_mask)
        if dna.ndim != 3 or dna.shape[0] != batch or dna.shape[2] != input_dim or dna.shape[1] < 1:
            raise ValueError(f"dna must have shape [samples, chunks, {input_dim}]")
        if pad.shape != dna.shape[:2] or not np.isin(pad, [False, True]).all():
            raise ValueError("dna_pad_mask must be boolean [samples, chunks]")
        pad = pad.astype(bool)
        if pad.all(1).any() or not np.isfinite(dna).all():
            raise ValueError("Each DNA sample needs a valid chunk; all embedding values must be finite")
    else:
        dna = np.zeros((batch, 1, input_dim), dtype=np.float32)
        pad = np.ones((batch, 1), dtype=bool)
    classes = cfg.model.get("meta_num_classes", None)
    if isinstance(classes, int):
        classes = [classes]
    if settings["use_metadata"] and classes:
        if meta_ids is None:
            raise ValueError("Configured metadata conditioning requires meta_ids from the training vocabulary")
        meta = np.asarray(meta_ids)
        if meta.shape != (batch, len(classes)) or not np.issubdtype(meta.dtype, np.integer):
            raise ValueError("meta_ids must be an integer [samples, metadata_fields] array")
        for i, count in enumerate(classes):
            if count is not None and (np.any(meta[:, i] < 0) or np.any(meta[:, i] >= int(count))):
                raise ValueError(f"Metadata IDs out of range for field {i}")
        meta = meta.astype(np.int64)
    else:
        meta = None
    return known, mask, dna, pad, meta


@torch.no_grad()
def sample_latent(cfg, dit, mae, edges, scale, known, mask, dna, pad, meta, num_steps):
    """Original deterministic DDIM updates on one batch in MAE abundance units."""
    settings = get_ablation_settings(cfg)
    latent = encode_abundance(known, mae, edges, scale, mask)
    latent, model_mask, model_meta = gate_condition_inputs(
        known_latent=latent, mask_missing=mask, meta_ids=meta, settings=settings,
    )
    schedule = build_schedule(cfg, known.device)
    if not 1 <= num_steps <= len(schedule):
        raise ValueError("num_steps must be between 1 and T")
    steps = torch.linspace(len(schedule) - 1, 0, steps=num_steps, device=known.device).long()
    pred_type = prediction_type(cfg)
    x_t = torch.randn((known.shape[0], known.shape[1], int(cfg.model.taxa_dim)), device=known.device)
    for idx, t_int in enumerate(steps):
        t_prev = int(steps[idx + 1].item()) if idx + 1 < steps.numel() else -1
        t_vec = torch.full((known.shape[0],), int(t_int.item()), dtype=torch.long, device=known.device)
        alpha_bar_t = schedule[t_int].view(1, 1, 1)
        alpha_bar_prev = schedule[t_prev].view(1, 1, 1) if t_prev >= 0 else torch.ones_like(alpha_bar_t)
        model_out = dit(
            x_t, t_vec, dna, pad, known_latent=latent, mask_missing=model_mask, meta=model_meta,
            use_dna_condition=settings["use_dna"], use_metadata_condition=settings["use_metadata"],
        ).float()
        alpha_t = torch.sqrt(alpha_bar_t).to(x_t)
        sigma_t = torch.sqrt(1.0 - alpha_bar_t).to(x_t)
        x0 = predict_x0(model_out, x_t, alpha_t, sigma_t, pred_type, scale)
        eps = predict_eps(model_out, x_t, alpha_t, sigma_t, pred_type)
        x_t = torch.sqrt(alpha_bar_prev) * x0 + torch.sqrt(1 - alpha_bar_prev) * eps if t_prev >= 0 else x0
    return decode_latent_to_abun(x_t, mae, edges, scale)


@torch.no_grad()
def generate_profiles(cfg, ckpt_path, known_abundance, mask_missing, *, abundance_scale,
                      dna=None, dna_pad_mask=None, meta_ids=None, device="cpu", num_steps=50, batch_size=8):
    """Generate relative abundance; observations retain their input float64 values."""
    if not np.isfinite(abundance_scale) or abundance_scale <= 0:
        raise ValueError("abundance_scale must be finite and positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    known, mask, dna, pad, meta = validate_inputs(cfg, known_abundance, mask_missing, dna, dna_pad_mask, meta_ids)
    device = torch.device(device)
    dit, mae, edges, scale = load_models(cfg, Path(ckpt_path), known.shape[1], device)
    outputs = []
    for start in range(0, len(known), batch_size):
        end = min(start + batch_size, len(known))
        tensor = lambda array, dtype: torch.as_tensor(array[start:end], dtype=dtype, device=device)
        prediction = sample_latent(
            cfg, dit, mae, edges, scale,
            torch.as_tensor(known[start:end] * abundance_scale, dtype=torch.float32, device=device), tensor(mask, torch.bool),
            tensor(dna, torch.float32), tensor(pad, torch.bool),
            tensor(meta, torch.long) if meta is not None else None, num_steps,
        )
        outputs.append(prediction.cpu().numpy() / abundance_scale)
    return residual_closure(np.vstack(outputs), known, mask)
