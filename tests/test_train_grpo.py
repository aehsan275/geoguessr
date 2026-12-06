from pathlib import Path

import pytest

from detective.train_grpo import compute_group_advantages, parse_args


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
