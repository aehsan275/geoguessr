import numpy as np
import pytest

from instinct.metrics import compute_geolocation_metrics


def test_compute_geolocation_metrics_perfect_and_contested():
    preds = [
        {
            "pred_lat": 43.47,
            "pred_lon": -80.54,
            "pred_country_iso2": "CA",
            "top1_confidence": 0.92,
            "top5": [{"lat": 43.47, "lon": -80.54, "country_iso2": "CA", "confidence": 0.92}],
        },
        {
            "pred_lat": 51.50,
            "pred_lon": -0.12,
            "pred_country_iso2": "UK",
            "top1_confidence": 0.50,
            "top5": [
                {"lat": 51.50, "lon": -0.12, "country_iso2": "UK", "confidence": 0.50},
                {"lat": 53.48, "lon": -2.24, "country_iso2": "GB", "confidence": 0.30},
            ],
        },
    ]
    metrics = compute_geolocation_metrics(
        preds,
        true_lats=np.array([43.47, 53.48]),
        true_lons=np.array([-80.54, -2.24]),
        true_countries=["Canada", "GB"],
        contested_threshold=0.85,
    )
    assert metrics["count"] == 2
    assert metrics["country_acc"] == 1.0
    assert metrics["top5_country_acc"] == 1.0
    assert metrics["top5_min_km_median"] == 0.0
    assert metrics["contested_frac"] == 0.5
    assert metrics["recall_25km"] == 0.5
    assert metrics["recall_750km"] == 1.0
    assert metrics["mean_score_25000"] == pytest.approx(metrics["mean_score_5000"] * 5.0, abs=0.1)
