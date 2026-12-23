import numpy as np
import pandas as pd
import torch

from data.pack_gsv import filter_weakness_targeted_rows
from eval.audit_weaknesses import audit_predictions, compute_keep_prob
from instinct.model import InstinctConfig, build_instinct_loss


def test_audit_predictions_and_keep_probs():
    records = [
        {"true_country_iso2": "FR", "pred_country_iso2": "FR", "distance_km": 40.0, "score_5000": 4901.0},
        {"true_country_iso2": "FR", "pred_country_iso2": "FR", "distance_km": 60.0, "score_5000": 4852.0},
        {"true_country_iso2": "BR", "pred_country_iso2": "AR", "distance_km": 1500.0, "score_5000": 2361.0},
        {"true_country_iso2": "BR", "pred_country_iso2": "BR", "distance_km": 900.0, "score_5000": 3188.0},
    ]
    audit, weights = audit_predictions(records, min_count=1)
    assert audit["total_samples"] == 4
    assert audit["worst_countries"][0]["country"] == "BR"
    assert audit["top_confusions"] == [{"true_country": "BR", "pred_country": "AR", "count": 1}]
    assert weights["country_keep_probs"]["BR"] == 1.0
    assert weights["country_keep_probs"]["FR"] == 0.12
    assert compute_keep_prob(0.87, 300.0) > 0.12


def test_instinct_loss_ohem_sample_weights():
    cfg = InstinctConfig(num_geocells=4, num_countries=2, country_loss_weight=0.5, offset_loss_weight=0.5)
    loss_fn = build_instinct_loss(
        cfg,
        neighbor_ids=np.array([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64),
        neighbor_probs=np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]], dtype=np.float32),
        geocell_to_country=np.array([0, 0, 1, 1], dtype=np.int64),
    )
    logits = torch.tensor([[3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -3.0]], dtype=torch.float32, requires_grad=True)
    ctry = torch.tensor([[3.0, 0.0], [-3.0, 3.0]], dtype=torch.float32)
    offs = torch.zeros((2, 2), dtype=torch.float32)
    gids = torch.tensor([0, 2], dtype=torch.long)

    unweighted, _ = loss_fn({"geocell_logits": logits, "country_logits": ctry, "offsets": offs}, gids, offs)
    weighted, _ = loss_fn(
        {"geocell_logits": logits, "country_logits": ctry, "offsets": offs},
        gids,
        offs,
        sample_weights=torch.tensor([1.0, 4.0], dtype=torch.float32),
    )
    assert torch.isfinite(weighted)
    assert float(weighted.detach()) > float(unweighted.detach())
    weighted.backward()
    assert logits.grad is not None


def test_filter_weakness_targeted_rows():
    df = pd.DataFrame(
        {
            "country_code": ["BR", "BR", "FR", "FR", "MK"],
            "panoid": ["p0", "p1", "p2", "p3", "p4"],
        }
    )
    kept = filter_weakness_targeted_rows(
        df,
        country_keep_probs={"BR": 1.0, "FR": 0.0},
        default_keep_prob=1.0,
        rng=np.random.default_rng(42),
    )
    assert kept["country_code"].tolist() == ["BR", "BR", "MK"]
