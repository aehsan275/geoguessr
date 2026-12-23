import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def compute_keep_prob(country_acc: float, mean_km: float) -> float:
    """Derive training keep-probability from per-country accuracy and mean distance error."""
    if country_acc < 0.85 or mean_km > 400.0:
        return 1.0
    if country_acc >= 0.90 and mean_km <= 250.0:
        return 0.12
    acc_sev = float(np.clip((0.90 - country_acc) / 0.05, 0.0, 1.0))
    km_sev = float(np.clip((mean_km - 250.0) / 150.0, 0.0, 1.0))
    sev = max(acc_sev, km_sev)
    return round(0.25 + 0.60 * sev, 4)


def audit_predictions(records: list[dict], min_count: int = 1, top_confusions: int = 25) -> tuple[dict, dict]:
    """Compute per-country weakness metrics, confusion pairs, and sampling keep-probabilities."""
    by_country: dict[str, list[dict]] = defaultdict(list)
    confusions: Counter[tuple[str, str]] = Counter()

    for r in records:
        true_c = str(r.get("true_country_iso2") or "").strip().upper()
        pred_c = str(r.get("pred_country_iso2") or "").strip().upper()
        if not true_c:
            continue
        by_country[true_c].append(r)
        if pred_c and pred_c != true_c:
            confusions[(true_c, pred_c)] += 1

    country_rows: list[dict] = []
    country_keep_probs: dict[str, float] = {}

    for c, rows in by_country.items():
        if len(rows) < min_count:
            continue
        dists = np.array([float(x.get("distance_km", 0.0)) for x in rows], dtype=np.float64)
        scores = np.array([float(x.get("score_5000", 0.0)) for x in rows], dtype=np.float64)
        acc = float(np.mean([str(x.get("pred_country_iso2") or "").strip().upper() == c for x in rows]))
        mean_km = float(dists.mean())
        median_km = float(np.median(dists))
        mean_score = float(scores.mean())
        keep_p = compute_keep_prob(acc, mean_km)
        country_keep_probs[c] = keep_p
        country_rows.append(
            {
                "country": c,
                "count": len(rows),
                "country_acc": round(acc, 4),
                "mean_score_5000": round(mean_score, 2),
                "mean_km": round(mean_km, 2),
                "median_km": round(median_km, 2),
                "keep_prob": keep_p,
            }
        )

    country_rows.sort(key=lambda x: (x["mean_score_5000"], -x["mean_km"]))
    top_conf_list = [
        {"true_country": tc, "pred_country": pc, "count": cnt}
        for (tc, pc), cnt in confusions.most_common(max(0, int(top_confusions)))
    ]

    all_dists = np.array([float(r.get("distance_km", 0.0)) for r in records], dtype=np.float64) if records else np.zeros(1)
    all_scores = np.array([float(r.get("score_5000", 0.0)) for r in records], dtype=np.float64) if records else np.zeros(1)
    audit = {
        "total_samples": len(records),
        "num_countries": len(country_rows),
        "overall_mean_score_5000": round(float(all_scores.mean()), 2) if records else 0.0,
        "overall_median_km": round(float(np.median(all_dists)), 2) if records else 0.0,
        "worst_countries": country_rows[:25],
        "all_countries": country_rows,
        "top_confusions": top_conf_list,
    }
    weights = {
        "default_keep_prob": 1.0,
        "country_keep_probs": country_keep_probs,
    }
    return audit, weights


def load_candidate_jsonl(paths: list[Path]) -> list[dict]:
    """Load prediction records from one or more `eval-instinct --out-candidates` JSONL files."""
    records: list[dict] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit per-country model weaknesses and generate sampling weights.")
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--out-audit", type=Path, required=True)
    p.add_argument("--out-weights", type=Path, default=None)
    p.add_argument("--min-count", type=int, default=3)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_candidate_jsonl(args.candidates)
    audit, weights = audit_predictions(records, min_count=args.min_count)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if args.out_weights is not None:
        args.out_weights.parent.mkdir(parents=True, exist_ok=True)
        args.out_weights.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {audit['total_samples']} samples across {audit['num_countries']} countries.", flush=True)


if __name__ == "__main__":
    main()
