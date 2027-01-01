import numpy as np
import pandas as pd
import pytest

from common.geo import haversine_km
from data.build_geocells import assign_geocells
from instinct.geo_targets import (
    OFFSET_DLAT_CLIP,
    OFFSET_DLON_CLIP,
    GeocellAssigner,
    build_haversine_soft_targets,
    decode_predictions,
    load_geocell_table,
)


def _write_test_geocells(path) -> None:
    df = pd.DataFrame(
        {
            "geocell_id": [0, 1, 2, 3],
            "country_iso2": ["CA", "CA", "US", "JP"],
            "region_name": ["Waterloo", "Toronto", "New York", "Tokyo"],
            "centroid_lat": [43.47, 43.65, 40.71, 35.68],
            "centroid_lon": [-80.54, -79.38, -74.01, 179.90],
            "train_count": [100, 200, 150, 120],
            "radius_p90_km": [10.0, 12.0, 15.0, 14.0],
        }
    )
    df.to_parquet(path, index=False)


def test_load_geocell_table_and_soft_targets(tmp_path):
    p = tmp_path / "geocells.parquet"
    _write_test_geocells(p)
    table = load_geocell_table(p)
    assert table.num_geocells == 4
    assert table.num_countries == 3
    assert table.unique_countries == ["CA", "JP", "US"]

    ids, probs = build_haversine_soft_targets(table, tau_km=100.0, top_k=3, chunk_size=2)
    assert ids.shape == (4, 3)
    assert probs.shape == (4, 3)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-5)

    # Row 0 (Waterloo): nearest must be self (0), then Toronto (1), then New York (2)
    assert ids[0].tolist() == [0, 1, 2]
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]
    d01 = haversine_km(43.47, -80.54, 43.65, -79.38)
    expected_ratio = np.exp(-d01 / 100.0)
    assert probs[0, 1] / probs[0, 0] == pytest.approx(expected_ratio, rel=1e-4)


def test_decode_predictions_offset_clipping_and_antimeridian(tmp_path):
    p = tmp_path / "geocells.parquet"
    _write_test_geocells(p)
    table = load_geocell_table(p)

    probs = np.array(
        [
            [0.05, 0.70, 0.15, 0.10],
            [0.05, 0.10, 0.15, 0.70],
        ],
        dtype=np.float64,
    )
    offsets = np.array(
        [
            [10.0, -10.0],  # should clip to (+2.0, -3.0)
            [0.0, 1.0],     # 179.90 + 1.0 -> wraps to -179.10
        ],
        dtype=np.float64,
    )
    decoded = decode_predictions(probs, offsets, table, top_k=3)
    assert decoded[0]["pred_geocell_id"] == 1
    assert decoded[0]["pred_country_iso2"] == "CA"
    assert decoded[0]["pred_lat"] == pytest.approx(43.65 + OFFSET_DLAT_CLIP, abs=1e-4)
    assert decoded[0]["pred_lon"] == pytest.approx(-79.38 - OFFSET_DLON_CLIP, abs=1e-4)
    assert [c["geocell_id"] for c in decoded[0]["top5"]] == [1, 2, 3]

    assert decoded[1]["pred_geocell_id"] == 3
    assert decoded[1]["pred_lon"] == pytest.approx(-179.10, abs=1e-4)


def test_geocell_assigner_matches_assign_geocells(tmp_path):
    p = tmp_path / "geocells.parquet"
    _write_test_geocells(p)
    df_cells = pd.read_parquet(p)
    table = load_geocell_table(p)
    assigner = GeocellAssigner(table)

    pts = pd.DataFrame(
        {
            "latitude": [43.50, 40.80, 35.70, 51.50],
            "longitude": [-80.50, -74.05, -179.95, -0.12],
            "country_iso2": ["CA", "US", "JP", "GB"],
        }
    )
    expected = assign_geocells(pts, df_cells)
    gids, dlat, dlon = assigner.assign_batch(
        pts["latitude"].to_numpy(),
        pts["longitude"].to_numpy(),
        pts["country_iso2"].tolist(),
    )
    assert gids.tolist() == expected["geocell_id"].tolist()
    np.testing.assert_allclose(
        dlat, np.clip(expected["dlat"].to_numpy(), -OFFSET_DLAT_CLIP, OFFSET_DLAT_CLIP), atol=1e-5
    )
    np.testing.assert_allclose(
        dlon, np.clip(expected["dlon"].to_numpy(), -OFFSET_DLON_CLIP, OFFSET_DLON_CLIP), atol=1e-5
    )


def test_decode_predictions_bayes_optimal_cluster_vs_peak(tmp_path):
    p = tmp_path / "geocells.parquet"
    df = pd.DataFrame(
        {
            "geocell_id": [0, 1, 2, 3, 4],
            "country_iso2": ["CA", "CA", "CA", "CA", "JP"],
            "region_name": ["G0", "G1", "G2", "G3", "Tokyo"],
            "centroid_lat": [43.5, 43.8, 43.2, 44.0, 35.68],
            "centroid_lon": [-80.5, -79.4, -79.8, -80.1, 139.77],
            "train_count": [100, 100, 100, 100, 100],
            "radius_p90_km": [10.0] * 5,
        }
    )
    df.to_parquet(p, index=False)
    table = load_geocell_table(p)

    # Raw argmax peak is JP (0.25), but 4 nearby CA cells sum to 0.60 mass.
    probs = np.array(
        [
            [0.15, 0.15, 0.15, 0.15, 0.25],
            [0.99, 0.0025, 0.0025, 0.0025, 0.0025],
        ],
        dtype=np.float64,
    )
    offsets = np.array([[0.0, 0.0], [0.25, -0.35]], dtype=np.float64)

    arg_dec = decode_predictions(probs, offsets, table, top_k=5, mode="argmax")
    bay_dec = decode_predictions(probs, offsets, table, top_k=5, mode="bayes")

    assert arg_dec[0]["pred_country_iso2"] == "JP"
    assert bay_dec[0]["pred_country_iso2"] == "CA"
    assert "expected_score_5000" in bay_dec[0]
    assert bay_dec[0]["top5"][0]["country_iso2"] == "JP"

    # Pinpoint 99% case preserves exact top-1 offset coordinate.
    assert bay_dec[1]["pred_country_iso2"] == "CA"
    assert bay_dec[1]["pred_lat"] == pytest.approx(43.5 + 0.25, abs=0.05)
    assert bay_dec[1]["pred_lon"] == pytest.approx(-80.5 - 0.35, abs=0.05)

    with pytest.raises(ValueError, match="Unknown decode mode"):
        decode_predictions(probs, offsets, table, mode="invalid")
