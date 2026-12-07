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


def is_hard_round(record: dict, min_error_km: float = 100.0, top25_gain_km: float = 25.0) -> bool:
    """Return True if Instinct #1 is wrong/far or `#2–#5` beats `#1` by >= `top25_gain_km`."""
    pred_c, true_c = record.get("pred_country_iso2"), record.get("true_country_iso2")
    if pred_c and true_c and pred_c != true_c:
        return True
    dist1 = float(record.get("distance_km", 0.0))
    if dist1 > min_error_km:
        return True
    top5 = record.get("top5") or []
    t_lat, t_lon = record.get("true_lat"), record.get("true_lon")
    if len(top5) >= 2 and t_lat is not None and t_lon is not None:
        best_alt = min(
            haversine_km(float(c["lat"]), float(c["lon"]), float(t_lat), float(t_lon))
            for c in top5[1:]
        )
        if best_alt + top25_gain_km < dist1:
            return True
    return False


def _take_capped(
    pool: list[dict],
    limit: int,
    max_per_country: int,
    country_counts: dict[str, int],
    rng: np.random.Generator,
) -> list[dict]:
    picked: list[dict] = []
    for idx in rng.permutation(len(pool)):
        if len(picked) >= limit:
            break
        rec = pool[int(idx)]
        country = str(rec.get("true_country_iso2") or rec.get("pred_country_iso2") or "XX")
        if country_counts.get(country, 0) >= max_per_country:
            continue
        country_counts[country] = country_counts.get(country, 0) + 1
        picked.append(rec)
    return picked


def select_contested_samples(
    candidates_path: Path,
    out_path: Path,
    max_samples: int = 8000,
    conf_threshold: float = 0.85,
    spread_km: float = 150.0,
    max_per_country: int = 400,
    hard_frac: float = 0.0,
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
    selected: list[dict] = []
    country_counts: dict[str, int] = {}
    selected_hard = 0

    if hard_frac > 0.0:
        hard_pool = [r for r in contested if is_hard_round(r)]
        easy_pool = [r for r in contested if not is_hard_round(r)]
        hard_target = int(round(max_samples * min(1.0, hard_frac)))
        hard_picked = _take_capped(hard_pool, hard_target, max_per_country, country_counts, rng)
        selected_hard = len(hard_picked)
        easy_picked = _take_capped(easy_pool, max_samples - len(hard_picked), max_per_country, country_counts, rng)
        selected = hard_picked + easy_picked
        if len(selected) > 1:
            selected = [selected[int(i)] for i in rng.permutation(len(selected))]
    else:
        selected = _take_capped(contested, max_samples, max_per_country, country_counts, rng)
        selected_hard = sum(1 for r in selected if is_hard_round(r))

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
        "selected_hard": selected_hard,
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
    parser.add_argument("--hard-frac", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    stats = select_contested_samples(
        args.candidates,
        args.output,
        max_samples=args.max_samples,
        conf_threshold=args.conf_threshold,
        spread_km=args.spread_km,
        max_per_country=args.max_per_country,
        hard_frac=args.hard_frac,
        seed=args.seed,
    )
    print(f"Selected contested samples: {stats}")


if __name__ == "__main__":
    main()
