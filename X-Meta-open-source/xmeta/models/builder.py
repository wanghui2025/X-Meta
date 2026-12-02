from typing import Any, Optional

from .diffusion.xmeta_dit import XMetaDiT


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


def build_model(cfg: Any, dna_encoder: Optional[Any] = None):
    """
    Construct model from config. dna_encoder argument is ignored for xmeta_dit;
    pass dna encoder config via cfg.model.dna_encoder.
    """
    model_cfg = _cfg_get(cfg, "model", cfg)
    model_type = _cfg_get(model_cfg, "type")

    if model_type == "xmeta_dit":
        dna_conf_raw = _cfg_get(
            model_cfg,
            "dna_encoder",
            {"input_dim": 768, "output_dim": 512, "dropout": 0.1},
        )
        dna_conf = dict(dna_conf_raw) if hasattr(dna_conf_raw, "items") else dna_conf_raw

        student_conf_raw = _cfg_get(
            model_cfg,
            "student",
            None,
        )
        student_conf = dict(student_conf_raw) if hasattr(student_conf_raw, "items") else student_conf_raw
        meta_num_classes = _cfg_get(model_cfg, "meta_num_classes", None)
        if meta_num_classes is not None and not isinstance(meta_num_classes, (list, tuple)):
            # OmegaConf ListConfig / other sequence-like objects
            try:
                meta_num_classes = list(meta_num_classes)
            except Exception:
                pass
        # support both names: meta_dim / meta_emb_dim
        meta_dim = _cfg_get(model_cfg, "meta_dim", _cfg_get(model_cfg, "meta_emb_dim", None))

        return XMetaDiT(
            dna_encoder=dna_conf,
            student=student_conf,
            meta_num_classes=meta_num_classes,
            meta_dim=meta_dim,
            taxa_dim=_cfg_get(model_cfg, "taxa_dim", 512),
            hidden_dim=_cfg_get(model_cfg, "hidden_dim", 512),
            depth=_cfg_get(model_cfg, "depth", 6),
            num_heads=_cfg_get(model_cfg, "num_heads", 8),
            cond_dropout_prob=_cfg_get(model_cfg, "cond_dropout_prob", 0.0),
        )

    raise ValueError(f"Unsupported model type: {model_type}")
