from pathlib import Path

from detective.eval_detective import (
    DEFAULT_VLM_MODEL,
    build_gated_record,
    parse_args,
    resolve_prediction,
    should_skip_detective,
)


def test_gating_and_fallback_to_instinct():
    cand = {
        "id": "x1",
        "pred_lat": 43.47,
        "pred_lon": -80.54,
        "pred_country_iso2": "CA",
        "top1_confidence": 0.90,
        "distance_km": 10.0,
        "score_5000": 4975.06,
        "top5": [],
    }
    assert should_skip_detective(cand, gate_conf=0.85) is True
    assert should_skip_detective(cand, gate_conf=0.95) is False
    assert should_skip_detective(cand, gate_conf=None) is False

    meta = {"id": "x1", "latitude": 43.47, "longitude": -80.54, "country_iso2": "CA"}
    gated = build_gated_record(meta, cand)
    assert gated["gated"] is True
    assert gated["pred_country_iso2"] == "CA"

    bad_rollout = {"final_text": "not valid tags", "used_zoom": True, "zoom_valid": False, "zoom_box": None}
    fallback = resolve_prediction(bad_rollout, meta, cand)
    assert fallback["format_valid"] is False
    assert fallback["pred_lat"] == 43.47
    assert fallback["pred_country_iso2"] == "CA"


def test_eval_detective_parse_args():
    args = parse_args(["--tar", "val_200.tar", "--mode", "base", "--max-samples", "50"])
    assert args.tar == Path("val_200.tar")
    assert args.mode == "base"
    assert args.max_samples == 50
    assert args.batch_size == 16
    assert args.max_new_tokens == 160
    assert args.backend == "hf"
    assert args.model_id == DEFAULT_VLM_MODEL
    assert args.hard_cap_cad == 400.0

    custom = parse_args(["--tar", "val_200.tar", "--batch-size", "8", "--backend", "vllm"])
    assert custom.batch_size == 8
    assert custom.backend == "vllm"
