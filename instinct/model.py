from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_BACKBONE = "vit_so400m_patch14_siglip_384"


@dataclass
class InstinctConfig:
    backbone_name: str = DEFAULT_BACKBONE
    image_size: int = 384
    num_geocells: int = 5000
    num_countries: int = 222
    dropout: float = 0.1
    smooth_tau_km: float = 75.0
    smooth_top_k: int = 64
    country_loss_weight: float = 0.25
    offset_loss_weight: float = 0.5
    offset_beta: float = 0.25
    grad_checkpointing: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "InstinctConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def compute_sparse_soft_ce_np(
    logits: np.ndarray,
    targets: np.ndarray,
    neighbor_ids: np.ndarray,
    neighbor_probs: np.ndarray,
) -> float:
    """Pure-NumPy reference for Haversine-smoothed sparse cross-entropy loss."""
    logits_f = np.asarray(logits, dtype=np.float64)
    shifted = logits_f - logits_f.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    t = np.asarray(targets, dtype=np.int64)
    nbr_idx = neighbor_ids[t]
    nbr_w = np.asarray(neighbor_probs[t], dtype=np.float64)
    row_arange = np.arange(len(t))[:, None]
    picked_log_probs = log_probs[row_arange, nbr_idx]
    return float(-np.sum(nbr_w * picked_log_probs, axis=1).mean())


def build_instinct_model(config: InstinctConfig, pretrained: bool = True):
    """Build the SigLIP-SO400M backbone with geocell, country, and offset heads."""
    import timm
    import torch.nn as nn

    class InstinctModel(nn.Module):
        def __init__(self, cfg: InstinctConfig) -> None:
            super().__init__()
            self.config = cfg
            self.backbone = timm.create_model(cfg.backbone_name, pretrained=pretrained, num_classes=0)
            if cfg.grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(True)
            feat_dim = int(self.backbone.num_features)
            self.head_norm = nn.LayerNorm(feat_dim)
            self.head_drop = nn.Dropout(cfg.dropout)
            self.geocell_head = nn.Linear(feat_dim, cfg.num_geocells)
            self.country_head = nn.Linear(feat_dim, cfg.num_countries)
            self.offset_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Linear(256, 2),
            )

        def forward(self, images):
            feats = self.backbone(images)
            feats = self.head_drop(self.head_norm(feats))
            return {
                "geocell_logits": self.geocell_head(feats),
                "country_logits": self.country_head(feats),
                "offsets": self.offset_head(feats),
            }

        def set_backbone_trainable(self, trainable: bool) -> None:
            for p in self.backbone.parameters():
                p.requires_grad = trainable

        def parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float) -> list[dict]:
            decay_bb, no_decay_bb = [], []
            decay_head, no_decay_head = [], []
            for name, param in self.named_parameters():
                is_no_decay = param.ndim <= 1 or name.endswith(".bias")
                if name.startswith("backbone."):
                    (no_decay_bb if is_no_decay else decay_bb).append(param)
                else:
                    (no_decay_head if is_no_decay else decay_head).append(param)
            groups = []
            for params, lr, wd in (
                (decay_bb, backbone_lr, weight_decay),
                (no_decay_bb, backbone_lr, 0.0),
                (decay_head, head_lr, weight_decay),
                (no_decay_head, head_lr, 0.0),
            ):
                if params:
                    groups.append({"params": params, "lr": lr, "weight_decay": wd})
            return groups

    return InstinctModel(config)


def build_instinct_loss(
    config: InstinctConfig,
    neighbor_ids: np.ndarray,
    neighbor_probs: np.ndarray,
    geocell_to_country: np.ndarray,
):
    """Build composite Haversine-smoothed geocell CE + country CE + SmoothL1 offset loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class InstinctLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("neighbor_ids", torch.as_tensor(neighbor_ids, dtype=torch.long))
            self.register_buffer("neighbor_probs", torch.as_tensor(neighbor_probs, dtype=torch.float32))
            self.register_buffer("geocell_to_country", torch.as_tensor(geocell_to_country, dtype=torch.long))
            self.country_weight = float(config.country_loss_weight)
            self.offset_weight = float(config.offset_loss_weight)
            self.offset_beta = float(config.offset_beta)

        def forward(self, outputs: dict, geocell_targets, target_offsets, sample_weights=None):
            log_probs = F.log_softmax(outputs["geocell_logits"].float(), dim=-1)
            nbr_idx = self.neighbor_ids[geocell_targets]
            nbr_w = self.neighbor_probs[geocell_targets]
            geo_vec = -(nbr_w * torch.gather(log_probs, dim=-1, index=nbr_idx)).sum(dim=-1)

            country_targets = self.geocell_to_country[geocell_targets]
            ctry_vec = F.cross_entropy(outputs["country_logits"].float(), country_targets, reduction="none")

            off_vec = F.smooth_l1_loss(
                outputs["offsets"].float(),
                target_offsets.float(),
                beta=self.offset_beta,
                reduction="none",
            ).mean(dim=-1)

            if sample_weights is not None:
                w = sample_weights.float()
                w = w / w.mean().clamp_min(1e-6)
                geocell_loss = (w * geo_vec).mean()
                country_loss = (w * ctry_vec).mean()
                offset_loss = (w * off_vec).mean()
            else:
                geocell_loss = geo_vec.mean()
                country_loss = ctry_vec.mean()
                offset_loss = off_vec.mean()

            total = geocell_loss + self.country_weight * country_loss + self.offset_weight * offset_loss
            stats = {
                "loss": float(total.detach()),
                "geocell_loss": float(geocell_loss.detach()),
                "country_loss": float(country_loss.detach()),
                "offset_loss": float(offset_loss.detach()),
            }
            return total, stats

    return InstinctLoss()
