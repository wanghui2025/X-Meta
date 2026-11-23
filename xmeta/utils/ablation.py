from typing import Any, Dict, Optional, Tuple

import torch


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        try:
            return cfg.get(key, default)
        except Exception:
            pass
    return getattr(cfg, key, default)


def get_ablation_settings(cfg: Any) -> Dict[str, Any]:
    ablation_cfg = _cfg_get(cfg, "ablation", None)
    enabled = bool(_cfg_get(ablation_cfg, "enable", False))
    settings = {
        "enable": enabled,
        "tag": _cfg_get(ablation_cfg, "tag", "full"),
        "use_local": True,
        "use_metadata": True,
        "use_dna": True,
    }
    if not enabled:
        return settings

    settings["use_local"] = bool(_cfg_get(ablation_cfg, "use_local", True))
    settings["use_metadata"] = bool(_cfg_get(ablation_cfg, "use_metadata", True))
    settings["use_dna"] = bool(_cfg_get(ablation_cfg, "use_dna", True))
    return settings


def gate_condition_inputs(
    *,
    known_latent: Optional[torch.Tensor],
    mask_missing: Optional[torch.Tensor],
    meta_ids: Optional[torch.Tensor],
    settings: Dict[str, Any],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not settings.get("use_local", True):
        known_latent = None
        mask_missing = None
    if not settings.get("use_metadata", True):
        meta_ids = None
    return known_latent, mask_missing, meta_ids
