from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from instinct.geo_targets import GeocellTable
from serve.predict import apply_openguessr_hud_crop, predict_image


class _FakeAZModel:
    def __init__(self, num_geocells: int = 3) -> None:
        self.az_config = SimpleNamespace(num_zoom_turns=2)
        self.num_geocells = num_geocells
        self.crop_calls = 0

    def eval(self) -> None:
        pass

    def encode_overview(self, ov_t: torch.Tensor) -> dict:
        bsz = ov_t.shape[0]
        logits = torch.tensor([[0.1, 4.0, 0.2]], dtype=torch.float32).expand(bsz, -1)
        return {
            "h_ov": torch.ones((bsz, 8), dtype=torch.float32),
            "patch_tokens": torch.ones((bsz, 4, 8), dtype=torch.float32),
            "geocell_logits": logits,
            "offsets": torch.zeros((bsz, 2), dtype=torch.float32),
        }

    def policy_logits(self, patch_tokens, logits, prev_actions=None) -> torch.Tensor:
        out = torch.full((patch_tokens.shape[0], 99), -10.0, dtype=torch.float32)
        if prev_actions is None:
            out[:, 5] = 5.0
        else:
            out[:, 0] = 5.0
        return out

    def step_fuse(self, h_state, crop_t, box_t, mask_t) -> dict:
        self.crop_calls += 1
        bsz = h_state.shape[0]
        return {
            "h_fused": h_state,
            "geocell_logits": torch.tensor([[0.1, 5.0, 0.2]], dtype=torch.float32).expand(bsz, -1),
            "offsets": torch.zeros((bsz, 2), dtype=torch.float32),
        }


def test_apply_openguessr_hud_crop():
    im = Image.new("RGB", (1000, 500), color=(10, 20, 30))
    cropped = apply_openguessr_hud_crop(im)
    assert cropped.size == (840, 300)


def test_predict_image_runs_active_zoom():
    table = GeocellTable(
        geocell_ids=np.array([0, 1, 2], dtype=np.int64),
        centroid_lats=np.array([10.0, 38.7, -23.5], dtype=np.float64),
        centroid_lons=np.array([10.0, -9.1, -46.6], dtype=np.float64),
        country_iso2=["US", "PT", "BR"],
        region_names=["R0", "Lisbon", "SP"],
        unique_countries=["BR", "PT", "US"],
        geocell_to_country_idx=np.array([2, 1, 0], dtype=np.int64),
    )
    model = _FakeAZModel(num_geocells=3)
    im = Image.new("RGB", (800, 400), color=(120, 130, 140))
    res = predict_image(model, im, table, image_size=32, hud_crop=True, device="cpu")
    assert res["pred_country_iso2"] == "PT"
    assert res["actions"] == [5, 0]
    assert model.crop_calls == 1
    assert len(res["top5"]) == 3
