import pytest

from infra.budget import (
    HARD_CAP_CAD,
    BudgetExceededError,
    BudgetWatchdog,
    check_launch_budget,
    clamp_cap_cad,
    load_ledger,
    main as budget_main,
    max_minutes_for_budget,
    record_spend,
    remaining_cad,
)


def test_clamp_cap_never_exceeds_400():
    assert clamp_cap_cad(250.0) == 250.0
    assert clamp_cap_cad(400.0) == 400.0
    assert clamp_cap_cad(999.0) == HARD_CAP_CAD
    with pytest.raises(ValueError):
        clamp_cap_cad(0.0)


def test_check_launch_budget_and_minutes():
    est = check_launch_budget("a2-highgpu-1g", max_minutes=60, prior_spend_cad=10.0)
    assert est == pytest.approx(2.272, abs=1e-3)

    with pytest.raises(BudgetExceededError, match="400.00 CAD"):
        check_launch_budget("a2-highgpu-1g", max_minutes=60, prior_spend_cad=399.0, hard_cap_cad=999.0)

    assert max_minutes_for_budget("a2-highgpu-1g", 2.272) == 60
    assert max_minutes_for_budget("e2-standard-8", 0.0) == 0


def test_record_spend_and_cli_status(tmp_path, capsys):
    ledger_path = tmp_path / "spend.json"
    assert load_ledger(ledger_path)["total_cad"] == 0.0

    ledger = record_spend(ledger_path, label="smoke", machine_type="a2-highgpu-1g", elapsed_seconds=360.0)
    assert ledger["total_cad"] == pytest.approx(0.2272, abs=1e-4)
    assert remaining_cad(ledger) == pytest.approx(400.0 - 0.2272, abs=1e-4)

    budget_main(["status", "--ledger", str(ledger_path)])
    out = capsys.readouterr().out
    assert "Hard Cap: $400.00 CAD" in out


def test_watchdog_aborts_on_run_cap_and_hard_cap():
    now = [0.0]

    def fake_clock():
        return now[0]

    # Run cap trigger
    aborted = []
    wd = BudgetWatchdog(
        hourly_usd=1.25,
        prior_spend_cad=0.0,
        hard_cap_cad=999.0,
        run_cap_cad=1.0,
        clock=fake_clock,
    )
    assert wd.hard_cap_cad == 400.0
    wd.check_or_abort(on_abort=lambda: aborted.append("called"))
    assert aborted == []

    now[0] = 3600.0  # 1 hr -> $1.775 CAD >= $1.00 run_cap
    with pytest.raises(BudgetExceededError, match="Budget abort triggered"):
        wd.check_or_abort(on_abort=lambda: aborted.append("called"))
    assert aborted == ["called"]

    # Hard 400 CAD cumulative cap trigger even if run_cap is None
    now[0] = 0.0
    wd2 = BudgetWatchdog(hourly_usd=1.25, prior_spend_cad=399.5, hard_cap_cad=999.0, clock=fake_clock)
    now[0] = 1800.0  # +0.8875 CAD -> 400.3875 >= 400.0
    with pytest.raises(BudgetExceededError):
        wd2.check_or_abort()
