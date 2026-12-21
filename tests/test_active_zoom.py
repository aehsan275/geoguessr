import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from common.geo import geoguessr_score, haversine_km
from detective.zoom_env import validate_zoom_box
from instinct.active_zoom import (
    NUM_ZOOM_ACTIONS,
    ZOOM_ACTION_GRID,
    ActiveZoomConfig,
    action_to_box_coords,
    build_active_zoom_model,
    expected_geoguessr_score_loss,
)


class _DummyBackbone(nn.Module):
    def __init__(self, feat_dim: int = 32, grid_side: int = 7) -> None:
        super().__init__()
        self.num_features = feat_dim
        self.num_prefix_tokens = 0
        self.grid_side = grid_side
        self.conv = nn.Conv2d(3, feat_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((grid_side, grid_side))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pool(self.conv(x))
        return feat.flatten(2).transpose(1, 2)

    def forward_head(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


class _DummyInstinct(nn.Module):
    def __init__(self, feat_dim: int = 32, num_geocells: int = 12, num_countries: int = 4) -> None:
        super().__init__()
        self.backbone = _DummyBackbone(feat_dim=feat_dim)
        self.head_norm = nn.LayerNorm(feat_dim)
        self.head_drop = nn.Identity()
        self.geocell_head = nn.Linear(feat_dim, num_geocells)
        self.country_head = nn.Linear(feat_dim, num_countries)
        self.offset_head = nn.Linear(feat_dim, 2)


def test_zoom_action_grid_and_coords():
    assert len(ZOOM_ACTION_GRID) == NUM_ZOOM_ACTIONS == 99
    assert ZOOM_ACTION_GRID[0] is None
    assert action_to_box_coords(0) == (0.0, 0.0, 1.0, 1.0)
    for aid in range(1, NUM_ZOOM_ACTIONS):
        box = ZOOM_ACTION_GRID[aid]
        assert box is not None
        ok, err = validate_zoom_box(box)
        assert ok is True, f"action {aid} invalid: {err}"
        coords = action_to_box_coords(aid)
        assert all(0.0 <= c <= 1.0 for c in coords)
        assert coords[0] < coords[2] and coords[1] < coords[3]


def test_active_zoom_zero_init_identity_and_no_zoom_mask():
    torch.manual_seed(0)
    base = _DummyInstinct()
    az = build_active_zoom_model(base, ActiveZoomConfig(policy_dim=16, fusion_hidden_dim=32, dropout=0.0))
    az.eval()

    ov_img = torch.randn(2, 3, 28, 28)
    crop_img = torch.randn(2, 3, 28, 28)
    ov_out = az.encode_overview(ov_img)

    p_logits = az.policy_logits(ov_out["patch_tokens"], ov_out["geocell_logits"])
    assert p_logits.shape == (2, NUM_ZOOM_ACTIONS)

    box_coords = torch.tensor([action_to_box_coords(5), action_to_box_coords(0)], dtype=torch.float32)
    zoom_mask = torch.tensor([1.0, 0.0], dtype=torch.float32)
    fused_out = az.fuse_crop(ov_out, crop_img, box_coords, zoom_mask)

    # Step 0 zero-init: fused outputs match overview outputs identically
    assert torch.allclose(fused_out["geocell_logits"], ov_out["geocell_logits"], atol=1e-6)
    assert torch.allclose(fused_out["offsets"], ov_out["offsets"], atol=1e-6)

    # Perturb fusion output weights: sample 1 (zoom_mask=0) must stay identical to overview
    with torch.no_grad():
        az.fusion_mlp[-1].bias.fill_(0.25)
    fused_2 = az.fuse_crop(ov_out, crop_img, box_coords, zoom_mask)
    assert not torch.allclose(fused_2["geocell_logits"][0], ov_out["geocell_logits"][0], atol=1e-5)
    assert torch.allclose(fused_2["geocell_logits"][1], ov_out["geocell_logits"][1], atol=1e-6)


def test_expected_geoguessr_score_loss_matches_numpy():
    cell_lats = np.array([43.47, 48.85, -33.86], dtype=np.float64)
    cell_lons = np.array([-80.54, 2.35, 151.20], dtype=np.float64)
    lat_r = np.radians(cell_lats)
    lon_r = np.radians(cell_lons)
    cell_xyz = torch.tensor(
        np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)]),
        dtype=torch.float32,
    )
    logits = torch.tensor([[2.0, 0.5, -1.0]], dtype=torch.float32, requires_grad=True)
    gt_lats = torch.tensor([48.85], dtype=torch.float32)
    gt_lons = torch.tensor([2.35], dtype=torch.float32)

    loss = expected_geoguessr_score_loss(logits, gt_lats, gt_lons, cell_xyz)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    probs = torch.softmax(logits.detach(), dim=-1).numpy()[0]
    dists = [haversine_km(48.85, 2.35, float(la), float(lo)) for la, lo in zip(cell_lats, cell_lons)]
    exp_score = sum(float(p) * geoguessr_score(d) for p, d in zip(probs, dists))
    expected_loss = 1.0 - exp_score / 5000.0
    assert math.isclose(float(loss.detach()), expected_loss, rel_tol=5e-4, abs_tol=5e-4)


def test_crop_lora_overview_bitwise_locked_and_turn2_masking():
    from instinct.model import InstinctConfig, build_instinct_model

    cfg = InstinctConfig(backbone_name="vit_tiny_patch16_224", num_geocells=8, num_countries=4, grad_checkpointing=False)
    base = build_instinct_model(cfg, pretrained=False)
    az = build_active_zoom_model(
        base,
        ActiveZoomConfig(policy_dim=16, fusion_hidden_dim=32, dropout=0.0, crop_lora_rank=4, crop_lora_blocks=2, num_zoom_turns=2),
    )
    az.eval()
    assert len(az.crop_lora_parameters()) == 8  # 2 blocks * (qkv + proj) * (A + B)

    ov_img = torch.randn(2, 3, 224, 224)
    crop_img = torch.randn(2, 3, 224, 224)
    ov_before = az.encode_overview(ov_img)
    crop_before = az.encode_crop(crop_img)

    # Mutate CropLoRA weights: overview must remain bitwise identical, crop must change
    torch.manual_seed(123)
    with torch.no_grad():
        for p in az.crop_lora_parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    ov_after = az.encode_overview(ov_img)
    crop_after = az.encode_crop(crop_img)
    assert torch.equal(ov_before["h_ov"], ov_after["h_ov"])
    assert torch.equal(ov_before["geocell_logits"], ov_after["geocell_logits"])
    assert not torch.allclose(crop_before, crop_after, atol=1e-5)

    p2 = az.policy_logits(ov_after["patch_tokens"], ov_after["geocell_logits"], prev_actions=[7, 0])
    assert p2[0, 7].item() < -1e8
    assert p2[1, 7].item() > -1e8
