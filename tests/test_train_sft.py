from pathlib import Path

from PIL import Image

from detective.train_sft import build_sft_example, find_oracle_pick, parse_args


def test_find_oracle_pick_and_build_sft_example():
    top5 = [
        {"country_iso2": "US", "region": "MI", "lat": 42.33, "lon": -83.05, "confidence": 0.55},
        {"country_iso2": "CA", "region": "ON", "lat": 43.47, "lon": -80.54, "confidence": 0.30},
    ]
    best_k, best_score, top1_score = find_oracle_pick(top5, gt_lat=43.47, gt_lon=-80.54)
    assert best_k == 2
    assert best_score > top1_score

    img = Image.new("RGB", (800, 600), color=(40, 80, 120))
    meta = {"id": "s1", "latitude": 43.47, "longitude": -80.54, "country_iso2": "CA"}
    cand = {"top1_confidence": 0.55, "top5": top5}

    ex_zoom = build_sft_example(img, meta, cand)
    assert ex_zoom["best_k"] == 2
    assert ex_zoom["used_zoom"] is True
    assert len(ex_zoom["turns"]) == 2
    assert "<zoom>" in ex_zoom["turns"][0][2]
    assert "<pick>2</pick>" in ex_zoom["turns"][1][2]

    ex_direct = build_sft_example(img, meta, cand, force_zoom=False)
    assert ex_direct["used_zoom"] is False
    assert len(ex_direct["turns"]) == 1
    assert "<pick>2</pick>" in ex_direct["turns"][0][2]


def test_train_sft_parse_args():
    args = parse_args(["--candidates", "oof_sft.jsonl", "--max-samples", "12000", "--grad-accum", "8"])
    assert args.candidates == Path("oof_sft.jsonl")
    assert args.max_samples == 12000
    assert args.grad_accum == 8
    assert args.epochs == 1
    assert args.hard_cap_cad == 400.0
