import math

import numpy as np
import pytest

from common.geo import (
    geoguessr_score,
    haversine_km,
    latlon_to_xyz,
    normalize_country_iso2,
    xyz_to_latlon,
)


def test_haversine_known_pairs():
    assert haversine_km(43.4723, -80.5449, 43.4723, -80.5449) == pytest.approx(0.0, abs=1e-9)
    # NYC to London is ~5570 km
    nyc_london = haversine_km(40.7128, -74.0060, 51.5074, -0.1278)
    assert nyc_london == pytest.approx(5570.2, abs=5.0)
    # Antipodes: half Earth circumference
    antipode = haversine_km(0.0, 0.0, 0.0, 180.0)
    assert antipode == pytest.approx(math.pi * 6371.0088, abs=1e-3)


def test_haversine_antimeridian_and_vectorized():
    d = haversine_km(10.0, 179.9, 10.0, -179.9)
    assert d < 25.0
    vec = haversine_km(np.array([0.0, 10.0]), np.array([0.0, 179.9]), np.array([0.0, 10.0]), np.array([0.0, -179.9]))
    assert vec.shape == (2,)
    assert vec[0] == pytest.approx(0.0)
    assert vec[1] == pytest.approx(d)


def test_geoguessr_score_curve():
    assert geoguessr_score(0.0) == pytest.approx(5000.0)
    assert geoguessr_score(2000.0) == pytest.approx(5000.0 / math.e)
    scores = geoguessr_score(np.array([0.0, 2000.0, 20000.0]))
    assert scores[0] == pytest.approx(5000.0)
    assert scores[2] > 0.0


@pytest.mark.parametrize("lat,lon", [(0.0, 0.0), (43.47, -80.54), (-33.86, 151.20), (64.14, -179.5), (-89.0, 179.9)])
def test_unit_sphere_roundtrip(lat, lon):
    x, y, z = latlon_to_xyz(lat, lon)
    assert x * x + y * y + z * z == pytest.approx(1.0, abs=1e-12)
    lat2, lon2 = xyz_to_latlon(x, y, z)
    assert lat2 == pytest.approx(lat, abs=1e-9)
    assert lon2 == pytest.approx(lon, abs=1e-9)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ca", "CA"),
        ("CAN", "CA"),
        ("UK", "GB"),
        ("Great Britain", "GB"),
        ("USA", "US"),
        ("U.S.A.", "US"),
        ("South Korea", "KR"),
        ("Russia", "RU"),
        ("Czechia", "CZ"),
        ("Türkiye", "TR"),
        ("Côte d'Ivoire", "CI"),
        ("DR Congo", "CD"),
        ("Kosovo", "XK"),
        ("XK", "XK"),
        ("Hong Kong", "HK"),
        ("Macau", "MO"),
        ("Unknownland", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_country_iso2(raw, expected):
    assert normalize_country_iso2(raw) == expected

