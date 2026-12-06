import json
from pathlib import Path

import pytest

from infra.budget import BudgetExceededError, BudgetWatchdog
from instinct.train_instinct import append_jsonl, cosine_lr_multiplier, estimate_total_steps, parse_args


def test_cosine_lr_multiplier_warmup_peak_decay_floor():
    assert cosine_lr_multiplier(0, warmup_steps=10, total_steps=100) == pytest.approx(0.1)
    assert cosine_lr_multiplier(9, warmup_steps=10, total_steps=100) == pytest.approx(1.0)
    assert cosine_lr_multiplier(10, warmup_steps=10, total_steps=100) == pytest.approx(1.0)
    mid = cosine_lr_multiplier(55, warmup_steps=10, total_steps=100, min_lr_ratio=0.05)
    assert 0.4 < mid < 0.6
    assert cosine_lr_multiplier(100, warmup_steps=10, total_steps=100, min_lr_ratio=0.05) == pytest.approx(0.05)


def test_estimate_total_steps_and_parse_args(tmp_path):
    assert estimate_total_steps(98, epochs=3, batch_size=64, grad_accum=2, max_steps=50) == 50
    est = estimate_total_steps(98, epochs=3, batch_size=64, grad_accum=2)
    assert 20000 < est < 25000

    args = parse_args(["--shards-dir", str(tmp_path), "--max-steps", "50", "--run-cap-cad", "1.5"])
    assert args.shards_dir == tmp_path
    assert args.max_steps == 50
    assert args.run_cap_cad == 1.5
    assert args.hard_cap_cad == 400.0


def test_append_jsonl_and_watchdog_abort_callback(tmp_path):
    log_file = tmp_path / "train_log.jsonl"
    append_jsonl(log_file, {"step": 1, "loss": 5.2})
    append_jsonl(log_file, {"step": 2, "loss": 4.8})
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [l["step"] for l in lines] == [1, 2]

    now = [0.0]
    wd = BudgetWatchdog(hourly_usd=1.25, prior_spend_cad=0.0, run_cap_cad=0.50, clock=lambda: now[0])
    saved = []
    now[0] = 3600.0
    with pytest.raises(BudgetExceededError):
        wd.check_or_abort(on_abort=lambda: saved.append(Path("abort_ckpt.pt")))
    assert saved == [Path("abort_ckpt.pt")]
