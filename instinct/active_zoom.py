from dataclasses import asdict, dataclass
import math

from common.geo import EARTH_RADIUS_KM
from detective.zoom_env import ZoomBox

NUM_ZOOM_ACTIONS = 99


def build_zoom_action_grid() -> list[ZoomBox | None]:
    """Return 99 deterministic actions: 0=NO_ZOOM, 1..49=7x7 250x250, 50..98=7x7 400x400."""
    actions: list[ZoomBox | None] = [None]
    tight_centers = (125, 250, 375, 500, 625, 750, 875)
    for cy in tight_centers:
        for cx in tight_centers:
            actions.append(ZoomBox(cx - 125, cy - 125, cx + 125, cy + 125))
    med_centers = (200, 300, 400, 500, 600, 700, 800)
    for cy in med_centers:
        for cx in med_centers:
            actions.append(ZoomBox(cx - 200, cy - 200, cx + 200, cy + 200))
    return actions


ZOOM_ACTION_GRID = build_zoom_action_grid()


def action_to_box_coords(action_id: int) -> tuple[float, float, float, float]:
    """Return normalized [0, 1] box coordinates for a discrete zoom action id."""
    if not (0 <= action_id < len(ZOOM_ACTION_GRID)):
        raise ValueError(f"action_id must be in [0, {len(ZOOM_ACTION_GRID) - 1}], got {action_id}")
    box = ZOOM_ACTION_GRID[action_id]
    if box is None:
        return (0.0, 0.0, 1.0, 1.0)
    return (box.x1 / 1000.0, box.y1 / 1000.0, box.x2 / 1000.0, box.y2 / 1000.0)


def expected_geoguessr_score_loss(
    geocell_logits,
    gt_lats,
    gt_lons,
    cell_xyz,
    scale_km: float = 2000.0,
):
    """Differentiable loss 1 - E[geoguessr_score]/5000 over all geocell centroids."""
    import torch

    lat_r = torch.deg2rad(gt_lats.float())
    lon_r = torch.deg2rad(gt_lons.float())
    cos_lat = torch.cos(lat_r)
    gt_xyz = torch.stack([cos_lat * torch.cos(lon_r), cos_lat * torch.sin(lon_r), torch.sin(lat_r)], dim=-1)

    dots = (gt_xyz @ cell_xyz.float().T).clamp(-1.0, 1.0)
    dists_km = 2.0 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(((1.0 - dots) * 0.5).clamp(min=0.0, max=1.0)))
    scores = 5000.0 * torch.exp(-dists_km / scale_km)
    probs = torch.softmax(geocell_logits.float(), dim=-1)
    expected_score = (probs * scores).sum(dim=-1)
    return (1.0 - expected_score / 5000.0).mean()


@dataclass
class ActiveZoomConfig:
    policy_dim: int = 256
    fusion_hidden_dim: int = 1024
    dropout: float = 0.1
    grid_size: int = 7

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ActiveZoomConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def build_active_zoom_model(instinct_model, config: ActiveZoomConfig | None = None):
    """Wrap an InstinctModel with a spatial zoom policy head and zero-init residual fusion head."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = config or ActiveZoomConfig()

    class ActiveZoomModel(nn.Module):
        def __init__(self, base_model, az_cfg: ActiveZoomConfig) -> None:
            super().__init__()
            self.instinct = base_model
            self.az_config = az_cfg
            feat_dim = int(base_model.backbone.num_features)

            self.policy_proj = nn.Conv2d(feat_dim, az_cfg.policy_dim, kernel_size=3, padding=1)
            self.policy_pool = nn.AdaptiveAvgPool2d((az_cfg.grid_size, az_cfg.grid_size))
            self.policy_spatial_head = nn.Conv2d(az_cfg.policy_dim + 2, 2, kernel_size=1)
            self.no_zoom_head = nn.Sequential(
                nn.Linear(az_cfg.policy_dim + 2, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

            fusion_out = nn.Linear(az_cfg.fusion_hidden_dim, feat_dim)
            nn.init.zeros_(fusion_out.weight)
            nn.init.zeros_(fusion_out.bias)
            self.fusion_mlp = nn.Sequential(
                nn.LayerNorm(3 * feat_dim + 4),
                nn.Linear(3 * feat_dim + 4, az_cfg.fusion_hidden_dim),
                nn.GELU(),
                nn.Dropout(az_cfg.dropout),
                nn.LayerNorm(az_cfg.fusion_hidden_dim),
                fusion_out,
            )

        def encode_overview(self, overview_tensor) -> dict:
            tokens = self.instinct.backbone.forward_features(overview_tensor)
            n_prefix = int(getattr(self.instinct.backbone, "num_prefix_tokens", 0))
            patch_tokens = tokens[:, n_prefix:, :]
            h_raw = self.instinct.backbone.forward_head(tokens)
            h_ov = self.instinct.head_drop(self.instinct.head_norm(h_raw))
            return {
                "h_ov": h_ov,
                "patch_tokens": patch_tokens,
                "geocell_logits": self.instinct.geocell_head(h_ov),
                "country_logits": self.instinct.country_head(h_ov),
                "offsets": self.instinct.offset_head(h_ov),
            }

        def policy_logits(self, patch_tokens, geocell_logits):
            probs = torch.softmax(geocell_logits.float(), dim=-1)
            max_prob = probs.max(dim=-1).values
            norm_ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1) / math.log(probs.shape[-1])
            unc = torch.stack([max_prob, norm_ent], dim=-1).to(patch_tokens.dtype)

            bsz, n_tok, dim = patch_tokens.shape
            side = int(round(math.sqrt(n_tok)))
            if side * side != n_tok:
                raise ValueError(f"Expected square patch token count, got {n_tok}")
            feat_map = patch_tokens.transpose(1, 2).reshape(bsz, dim, side, side)
            proj = F.gelu(self.policy_proj(feat_map))
            pooled = self.policy_pool(proj)
            unc_map = unc.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.az_config.grid_size, self.az_config.grid_size)
            spatial = self.policy_spatial_head(torch.cat([pooled, unc_map], dim=1)).reshape(bsz, 2 * self.az_config.grid_size * self.az_config.grid_size)
            global_feat = proj.mean(dim=(2, 3))
            no_zoom = self.no_zoom_head(torch.cat([global_feat, unc], dim=-1))
            return torch.cat([no_zoom, spatial], dim=-1)

        def encode_crop(self, crop_tensor):
            h_raw = self.instinct.backbone(crop_tensor)
            return self.instinct.head_norm(h_raw)

        def fuse_from_features(self, h_ov, h_crop, box_coords, zoom_mask) -> dict:
            fusion_in = torch.cat([h_ov, h_crop, h_crop - h_ov, box_coords.to(h_ov.dtype)], dim=-1)
            delta_h = self.fusion_mlp(fusion_in)
            h_fused = h_ov + zoom_mask.to(delta_h.dtype).unsqueeze(-1) * delta_h
            return {
                "geocell_logits": self.instinct.geocell_head(h_fused),
                "country_logits": self.instinct.country_head(h_fused),
                "offsets": self.instinct.offset_head(h_fused),
                "delta_h": delta_h,
            }

        def fuse_crop(self, overview_out: dict, crop_tensor, box_coords, zoom_mask) -> dict:
            h_crop = self.encode_crop(crop_tensor)
            return self.fuse_from_features(overview_out["h_ov"], h_crop, box_coords, zoom_mask)

    return ActiveZoomModel(instinct_model, cfg)
