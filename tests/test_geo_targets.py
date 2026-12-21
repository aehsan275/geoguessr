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
