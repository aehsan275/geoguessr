import argparse
import json
from pathlib import Path

import numpy as np


def build_duel_pack(predictions: list[dict], top_hardest: int = 25) -> dict:
    """Summarize prediction accuracy and extract the hardest misses for duel/error auditing."""
    if not predictions:
        return {
            "summary": {"count": 0, "mean_score_5000": 0.0, "median_km": 0.0, "mean_km": 0.0, "country_acc": None},
            "hardest_misses": [],
        }

    dists = np.array([float(p.get("distance_km", 0.0)) for p in predictions], dtype=np.float64)
    scores = np.array([float(p.get("score_5000", 0.0)) for p in predictions], dtype=np.float64)

    country_matches = [
        str(p.get("pred_country_iso2", "")).upper() == str(p.get("gt_country_iso2", "")).upper()
        for p in predictions
        if p.get("gt_country_iso2")
    ]
    country_acc = round(float(np.mean(country_matches)), 4) if country_matches else None

    ordered = sorted(predictions, key=lambda p: float(p.get("distance_km", 0.0)), reverse=True)
    hardest = ordered[: max(0, int(top_hardest))]

    return {
        "summary": {
            "count": len(predictions),
            "mean_score_5000": round(float(scores.mean()), 2),
            "median_km": round(float(np.median(dists)), 2),
            "mean_km": round(float(dists.mean()), 2),
            "country_acc": country_acc,
        },
        "hardest_misses": hardest,
    }


def export_duel_pack(input_json: Path, out_json: Path, top_hardest: int = 25) -> dict:
    """Load an evaluation JSON file, build a duel audit pack, and save it to `out_json`."""
    raw = json.loads(input_json.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        preds = raw
    elif isinstance(raw, dict):
        preds = raw.get("predictions") or raw.get("samples") or []
    else:
        raise ValueError(f"Unsupported JSON payload type in {input_json}: {type(raw).__name__}")

    pack = build_duel_pack(list(preds), top_hardest=top_hardest)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
    return pack


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export a duel-pack error audit JSON from evaluation predictions.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--top-hardest", type=int, default=25)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pack = export_duel_pack(args.input, args.out, top_hardest=args.top_hardest)
    print(json.dumps(pack["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
