import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

HARD_CAP_CAD = 400.0
USD_TO_CAD = 1.42
HOURLY_USD = {
    "c3-standard-8": 0.12,
    "e2-standard-8": 0.09,
    "a2-highgpu-1g": 1.60,
}
DEFAULT_LEDGER_PATH = Path("infra/spend_ledger.json")


class BudgetExceededError(RuntimeError):
    """Raised when launching or continuing a cloud job would exceed the CAD budget cap."""


def clamp_cap_cad(cap_cad: float) -> float:
    """Clamp any requested budget cap to `(0, HARD_CAP_CAD]`."""
    val = float(cap_cad)
    if val <= 0.0:
        raise ValueError(f"cap_cad must be positive, got {cap_cad}")
    return min(val, HARD_CAP_CAD)


def estimate_cost_usd(machine_type: str, max_minutes: int) -> float:
    """Return conservative worst-case USD cost for `max_minutes` on `machine_type`."""
    if max_minutes <= 0:
        raise ValueError(f"max_minutes must be positive, got {max_minutes}")
    if machine_type not in HOURLY_USD:
        raise ValueError(f"Unknown machine_type {machine_type!r}; allowed: {sorted(HOURLY_USD)}")
    return round(HOURLY_USD[machine_type] * (max_minutes / 60.0), 4)


def estimate_cost_cad(machine_type: str, max_minutes: int) -> float:
    """Return conservative worst-case CAD cost for `max_minutes` on `machine_type`."""
    return round(estimate_cost_usd(machine_type, max_minutes) * USD_TO_CAD, 4)


def load_ledger(path: Path = DEFAULT_LEDGER_PATH) -> dict:
    """Load the cumulative spend ledger JSON or return a fresh zeroed ledger."""
    if not path.exists():
        return {"hard_cap_cad": HARD_CAP_CAD, "total_cad": 0.0, "entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = list(data.get("entries", []))
    total = round(sum(float(e["cost_cad"]) for e in entries), 4)
    return {"hard_cap_cad": HARD_CAP_CAD, "total_cad": total, "entries": entries}


def remaining_cad(ledger: dict, hard_cap_cad: float = HARD_CAP_CAD) -> float:
    """Return remaining CAD budget under the clamped hard cap."""
    cap = clamp_cap_cad(hard_cap_cad)
    return max(0.0, round(cap - float(ledger.get("total_cad", 0.0)), 4))


def max_minutes_for_budget(machine_type: str, budget_cad: float) -> int:
    """Return integer floor of whole minutes affordable on `machine_type` within `budget_cad`."""
    if machine_type not in HOURLY_USD:
        raise ValueError(f"Unknown machine_type {machine_type!r}; allowed: {sorted(HOURLY_USD)}")
    if budget_cad <= 0.0:
        return 0
    cad_per_min = (HOURLY_USD[machine_type] * USD_TO_CAD) / 60.0
    return int((budget_cad + 1e-12) // cad_per_min)


def check_launch_budget(
    machine_type: str,
    max_minutes: int,
    prior_spend_cad: float = 0.0,
    hard_cap_cad: float = HARD_CAP_CAD,
) -> float:
    """Verify `prior_spend_cad + est_cad <= clamp_cap_cad(hard_cap_cad)` and return `est_cad`."""
    cap = clamp_cap_cad(hard_cap_cad)
    est_cad = estimate_cost_cad(machine_type, max_minutes)
    projected = float(prior_spend_cad) + est_cad
    if projected > cap + 1e-9:
        raise BudgetExceededError(
            f"Projected cumulative spend ${projected:.2f} CAD "
            f"(prior=${prior_spend_cad:.2f} + run=${est_cad:.2f}) exceeds hard cap ${cap:.2f} CAD"
        )
    return est_cad


def record_spend(
    path: Path,
    label: str,
    machine_type: str,
    elapsed_seconds: float,
    cost_cad: float | None = None,
) -> dict:
    """Append a spend entry to `path` atomically and return the updated ledger."""
    if elapsed_seconds < 0.0:
        raise ValueError(f"elapsed_seconds must be non-negative, got {elapsed_seconds}")
    if machine_type not in HOURLY_USD:
        raise ValueError(f"Unknown machine_type {machine_type!r}; allowed: {sorted(HOURLY_USD)}")
    computed_cad = round((elapsed_seconds / 3600.0) * HOURLY_USD[machine_type] * USD_TO_CAD, 4)
    final_cad = round(float(cost_cad), 4) if cost_cad is not None else computed_cad

    ledger = load_ledger(path)
    ledger["entries"].append(
        {
            "label": label,
            "machine_type": machine_type,
            "elapsed_seconds": round(float(elapsed_seconds), 2),
            "cost_cad": final_cad,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    ledger["hard_cap_cad"] = HARD_CAP_CAD
    ledger["total_cad"] = round(sum(float(e["cost_cad"]) for e in ledger["entries"]), 4)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return ledger


class BudgetWatchdog:
    """Wall-clock spend monitor that aborts mid-run if cumulative or per-run cap is reached."""

    def __init__(
        self,
        hourly_usd: float,
        prior_spend_cad: float = 0.0,
        hard_cap_cad: float = HARD_CAP_CAD,
        run_cap_cad: float | None = None,
        usd_to_cad: float = USD_TO_CAD,
        clock=time.monotonic,
    ) -> None:
        if hourly_usd <= 0.0:
            raise ValueError(f"hourly_usd must be positive, got {hourly_usd}")
        if run_cap_cad is not None and run_cap_cad <= 0.0:
            raise ValueError(f"run_cap_cad must be positive, got {run_cap_cad}")
        self.hourly_usd = float(hourly_usd)
        self.prior_spend_cad = float(prior_spend_cad)
        self.hard_cap_cad = clamp_cap_cad(hard_cap_cad)
        self.run_cap_cad = float(run_cap_cad) if run_cap_cad is not None else None
        self.usd_to_cad = float(usd_to_cad)
        self._clock = clock
        self._start = float(clock())

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    def run_spend_cad(self) -> float:
        return (self.elapsed_seconds() / 3600.0) * self.hourly_usd * self.usd_to_cad

    def cumulative_spend_cad(self) -> float:
        return self.prior_spend_cad + self.run_spend_cad()

    def should_abort(self) -> bool:
        if self.cumulative_spend_cad() >= self.hard_cap_cad:
            return True
        if self.run_cap_cad is not None and self.run_spend_cad() >= self.run_cap_cad:
            return True
        return False

    def check_or_abort(self, on_abort=None) -> None:
        if not self.should_abort():
            return
        run_cad = self.run_spend_cad()
        cum_cad = self.cumulative_spend_cad()
        if on_abort is not None:
            on_abort()
        raise BudgetExceededError(
            f"Budget abort triggered: run=${run_cad:.4f} CAD, cumulative=${cum_cad:.4f} CAD "
            f"(hard_cap=${self.hard_cap_cad:.2f} CAD, run_cap={self.run_cap_cad})"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manage hard $400 CAD spend ledger and caps.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Show cumulative spend and remaining CAD budget.")
    p_status.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)

    p_rec = sub.add_parser("record", help="Record a completed cloud job in the spend ledger.")
    p_rec.add_argument("--label", required=True)
    p_rec.add_argument("--machine-type", required=True, choices=tuple(HOURLY_USD))
    p_rec.add_argument("--seconds", type=float, required=True)
    p_rec.add_argument("--cost-cad", type=float, default=None)
    p_rec.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        ledger = load_ledger(args.ledger)
        rem = remaining_cad(ledger)
        print(
            f"Spent: ${ledger['total_cad']:.4f} CAD | "
            f"Remaining: ${rem:.4f} CAD | Hard Cap: ${HARD_CAP_CAD:.2f} CAD"
        )
    else:
        ledger = record_spend(
            args.ledger,
            label=args.label,
            machine_type=args.machine_type,
            elapsed_seconds=args.seconds,
            cost_cad=args.cost_cad,
        )
        print(f"Recorded '{args.label}'. Total cumulative spend: ${ledger['total_cad']:.4f} CAD")


if __name__ == "__main__":
    main()
