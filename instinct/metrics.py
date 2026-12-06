import numpy as np

from common.geo import geoguessr_score, haversine_km, normalize_country_iso2


def compute_geolocation_metrics(
    predictions: list[dict],
    true_lats: np.ndarray,
    true_lons: np.ndarray,
    true_countries: list[str],
    contested_threshold: float = 0.85,
) -> dict:
    """Compute locked GeoGuessr benchmark metrics from decoded top-5 predictions."""
    n = len(predictions)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty predictions")
    if len(true_lats) != n or len(true_lons) != n or len(true_countries) != n:
        raise ValueError("Length mismatch between predictions and ground-truth arrays")

    t_lats = np.asarray(true_lats, dtype=np.float64)
    t_lons = np.asarray(true_lons, dtype=np.float64)
    p_lats = np.array([float(p["pred_lat"]) for p in predictions], dtype=np.float64)
    p_lons = np.array([float(p["pred_lon"]) for p in predictions], dtype=np.float64)

    dists = haversine_km(p_lats, p_lons, t_lats, t_lons)
    scores = geoguessr_score(dists)

    country_hits = 0
    top5_country_hits = 0
    top5_min_dists = np.empty(n, dtype=np.float64)
    contested = 0

    for i, pred in enumerate(predictions):
        true_iso = normalize_country_iso2(true_countries[i])
        pred_iso = normalize_country_iso2(pred.get("pred_country_iso2"))
        if true_iso is not None and pred_iso == true_iso:
            country_hits += 1

        top5 = pred.get("top5") or [
            {"lat": pred["pred_lat"], "lon": pred["pred_lon"], "country_iso2": pred.get("pred_country_iso2")}
        ]
        if true_iso is not None and any(normalize_country_iso2(c.get("country_iso2")) == true_iso for c in top5):
            top5_country_hits += 1

        cand_dists = [
            float(haversine_km(float(c["lat"]), float(c["lon"]), float(t_lats[i]), float(t_lons[i])))
            for c in top5
        ]
        top5_min_dists[i] = min(cand_dists)
        if float(pred.get("top1_confidence", 0.0)) < contested_threshold:
            contested += 1

    mean_score = float(np.mean(scores))
    return {
        "count": n,
        "mean_score_5000": round(mean_score, 2),
        "mean_score_25000": round(mean_score * 5.0, 2),
        "median_km": round(float(np.median(dists)), 2),
        "mean_km": round(float(np.mean(dists)), 2),
        "country_acc": round(country_hits / n, 4),
        "recall_25km": round(float(np.mean(dists <= 25.0)), 4),
        "recall_200km": round(float(np.mean(dists <= 200.0)), 4),
        "recall_750km": round(float(np.mean(dists <= 750.0)), 4),
        "top5_country_acc": round(top5_country_hits / n, 4),
        "top5_min_km_median": round(float(np.median(top5_min_dists)), 2),
        "contested_frac": round(contested / n, 4),
    }
