from pathlib import Path

from PIL import Image
import pytest

from detective.train_grpo import compute_group_advantages, parse_args, reconstruct_rollout_from_record


def test_compute_group_advantages():
    assert compute_group_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_group_advantages([1.0]) == [0.0]

    advs = compute_group_advantages([-0.5, 0.5, 0.5, 1.5])
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    assert advs[0] < 0.0 < advs[-1]


def test_train_grpo_parse_args():
    args = parse_args(["--candidates", "cands.jsonl", "--steps", "200", "--group-size", "4"])
    assert args.candidates == Path("cands.jsonl")
    assert args.steps == 200
    assert args.group_size == 4
    assert args.temperature == 0.9
    assert args.max_new_tokens == 160
    assert args.resume_adapter is None
    assert args.hard_cap_cad == 400.0

    resumed = parse_args(["--candidates", "cands.jsonl", "--resume-adapter", "ckpt/adapter", "--temperature", "0.7"])
    assert resumed.resume_adapter == Path("ckpt/adapter")
    assert resumed.temperature == 0.7
    assert resumed.rollout_backend == "hf"
    assert resumed.rollout_chunk == 64

    vllm_args = parse_args(["--candidates", "cands.jsonl", "--rollout-backend", "vllm", "--rollout-chunk", "32", "--rerank"])
    assert vllm_args.rollout_backend == "vllm"
    assert vllm_args.rollout_chunk == 32
    assert vllm_args.rerank is True


def test_reconstruct_rollout_from_record():
    img = Image.new("RGB", (1200, 800), (80, 90, 100))
    zoom_ro = reconstruct_rollout_from_record(
        img,
        top5=None,
        rec={
            "turn1": "<zoom>[100, 200, 400, 500]</zoom>",
            "turn2": '<clues>Waterloo sign.</clues><guess>{"country": "CA", "lat": 43.47, "lon": -80.54}</guess>',
            "used_zoom": True,
            "zoom_valid": True,
            "zoom_box": [100.0, 200.0, 400.0, 500.0],
        },
    )
    assert zoom_ro["used_zoom"] is True
    assert len(zoom_ro["final_images"]) == 2
    assert zoom_ro["final_images"][1].size == (360, 240)
    assert len(zoom_ro["final_messages"]) == 4

    direct_ro = reconstruct_rollout_from_record(
        img,
        top5=None,
        rec={
            "turn1": '<clues>Direct.</clues><guess>{"country": "CA", "lat": 43.47, "lon": -80.54}</guess>',
            "turn2": None,
            "used_zoom": False,
            "zoom_valid": True,
            "zoom_box": None,
        },
    )
    assert direct_ro["used_zoom"] is False
    assert len(direct_ro["final_images"]) == 1
    assert len(direct_ro["final_messages"]) == 2

    rerank_ro = reconstruct_rollout_from_record(
        img,
        top5=[{"country_iso2": "CA", "region": "ON", "lat": 43.47, "lon": -80.54, "confidence": 0.7}],
        rec={
            "turn1": "<clues>Canadian sign.</clues><pick>1</pick>",
            "turn2": None,
            "used_zoom": False,
            "zoom_valid": True,
            "zoom_box": None,
        },
        rerank=True,
    )
    assert rerank_ro["rerank"] is True
    assert "<pick>" in rerank_ro["final_messages"][1]["content"][1]["text"]
