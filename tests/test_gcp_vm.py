import pytest

from infra.gcp_vm import (
    build_bucket_cmd,
    build_create_vm_cmd,
    build_delete_vm_cmd,
    build_stop_vm_cmd,
    estimate_cost_usd,
)


def test_estimate_cost_and_guardrail_cap():
    assert estimate_cost_usd("e2-standard-8", 60) == pytest.approx(0.09)
    assert estimate_cost_usd("a2-highgpu-1g", 15) == pytest.approx(0.3125)

    with pytest.raises(ValueError, match="exceeds max_cost_usd"):
        build_create_vm_cmd("gpu-box", "a2-highgpu-1g", max_minutes=60, max_cost_usd=0.70)

    with pytest.raises(ValueError):
        estimate_cost_usd("unknown-vm", 10)


def test_build_commands_include_spot_and_auto_stop():
    cmd = build_create_vm_cmd("smoke-a100", "a2-highgpu-1g", max_minutes=15, accelerator="type=nvidia-tesla-a100,count=1")
    joined = " ".join(cmd)
    assert "--provisioning-model=SPOT" in joined
    assert "--instance-termination-action=STOP" in joined
    assert "--max-run-duration=15m" in joined
    assert "--accelerator=type=nvidia-tesla-a100,count=1" in joined

    assert "buckets" in build_bucket_cmd("my-bucket")
    assert "stop" in build_stop_vm_cmd("smoke-a100")
    assert "--quiet" in build_delete_vm_cmd("smoke-a100")
