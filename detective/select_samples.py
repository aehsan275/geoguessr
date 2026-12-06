import argparse
import json
from pathlib import Path

import numpy as np

from common.geo import haversine_km


def is_contested(record: dict, conf_threshold: float = 0.85, spread_km: float = 150.0) -> bool:
    """Return True if Instinct is uncertain or its top-2 candidates disagree."""
    if float(record.get("top1_confidence", 0.0)) < conf_threshold:
        return True
    top5 = record.get("top5") or []
    if len(top5) >= 2:
        c1, c2 = top5[0], top5[1]
        if c1.get("country_iso2") != c2.get("country_iso2"):
            return True
        dist = haversine_km(float(c1["lat"]), float(c1["lon"]), float(c2["lat"]), float(c2["lon"]))
        if dist > spread_km:
            return True
    return False


def select_contested_samples(
    candidates_path: Path,
    out_path: Path,
    max_samples: int = 8000,
    conf_threshold: float = 0.85,
    spread_km: float = 150.0,
    max_per_country: int = 400,
    seed: int = 42,
) -> dict:
    """Filter Stage 1 candidate JSONL to balanced contested rounds for Zoom-GRPO."""
    records = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    contested = [r for r in records if is_contested(r, conf_threshold=conf_threshold, spread_km=spread_km)]

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(contested))
    selected: list[dict] = []
    country_counts: dict[str, int] = {}

    for idx in order:
        rec = contested[int(idx)]
        country = str(rec.get("true_country_iso2") or rec.get("pred_country_iso2") or "XX")
        if country_counts.get(country, 0) >= max_per_country:
            continue
        country_counts[country] = country_counts.get(country, 0) + 1
        selected.append(rec)
        if len(selected) >= max_samples:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    tmp.replace(out_path)

    return {
        "total_input": len(records),
        "total_contested": len(contested),
        "selected": len(selected),
        "countries": len(country_counts),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Select balanced contested rounds for Stage 2 Zoom-GRPO.")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--conf-threshold", type=float, default=0.85)
    parser.add_argument("--spread-km", type=float, default=150.0)
    parser.add_argument("--max-per-country", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    stats = select_contested_samples(
        args.candidates,
        args.output,
        max_samples=args.max_samples,
        conf_threshold=args.conf_threshold,
        spread_km=args.spread_km,
        max_per_country=args.max_per_country,
        seed=args.seed,
    )
    print(f"Selected contested samples: {stats}")


if __name__ == "__main__":
    main()
