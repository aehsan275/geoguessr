import numpy as np
import pandas as pd
import pytest

from data.build_geocells import allocate_cells_per_country, assign_geocells, fit_geocells


def test_allocate_cells_respects_min_one_and_caps():
    counts = {"US": 10000, "CA": 4000, "IS": 20, "VA": 3}
    alloc = allocate_cells_per_country(counts, total_cells=40, min_cell_size=50)
    assert sum(alloc.values()) == 40
    assert alloc["IS"] == 1
    assert alloc["VA"] == 1
    assert alloc["US"] > alloc["CA"] > alloc["IS"]


def test_fit_and_assign_country_scoped_and_antimeridian():
    rng = np.random.default_rng(42)
    # Country FJ spans the antimeridian (179.8 and -179.8)
    fj_lats = rng.normal(-17.8, 0.05, 80)
    fj_lons = np.where(rng.random(80) < 0.5, 179.85, -179.85)
    us_lats = np.concatenate([rng.normal(40.7, 0.2, 60), rng.normal(34.0, 0.2, 60)])
    us_lons = np.concatenate([rng.normal(-74.0, 0.2, 60), rng.normal(-118.2, 0.2, 60)])
    jp_lats = rng.normal(35.6, 0.2, 60)
    jp_lons = rng.normal(139.7, 0.2, 60)

    df = pd.DataFrame(
        {
            "latitude": np.concatenate([fj_lats, us_lats, jp_lats]),
            "longitude": np.concatenate([fj_lons, us_lons, jp_lons]),
            "country_iso2": ["FJ"] * 80 + ["US"] * 120 + ["JP"] * 60,
            "region": ["Fiji"] * 80 + ["East"] * 60 + ["West"] * 60 + ["Kanto"] * 60,
        }
    )

    geocells = fit_geocells(df, total_cells=6, min_cell_size=20, seed=42)
    assert len(geocells) == 6
    assert geocells["geocell_id"].tolist() == list(range(6))
    assert set(geocells["country_iso2"]) == {"FJ", "US", "JP"}

    # Fiji centroid must stay near +/-180, never near 0 longitude
    fj_cell = geocells[geocells["country_iso2"] == "FJ"].iloc[0]
    assert abs(fj_cell["centroid_lon"]) > 179.0

    assigned = assign_geocells(df, geocells)
    assert assigned["geocell_id"].isin(geocells["geocell_id"]).all()
    # Every row assigned to a cell of its own country
    cell_country = geocells.set_index("geocell_id")["country_iso2"].to_dict()
    assert all(cell_country[cid] == c for cid, c in zip(assigned["geocell_id"], assigned["country_iso2"]))
    # Antimeridian dlon stays small (< 1 deg), not ~360 deg
    fj_assigned = assigned[assigned["country_iso2"] == "FJ"]
    assert (fj_assigned["dlon"].abs() < 1.0).all()

    # Unknown country falls back cleanly to nearest global cell
    extra = pd.DataFrame({"latitude": [35.65], "longitude": [139.75], "country_iso2": ["ZZ"]})
    extra_assigned = assign_geocells(extra, geocells)
    assert cell_country[int(extra_assigned["geocell_id"].iloc[0])] == "JP"
    assert extra_assigned["dlat"].iloc[0] == pytest.approx(35.65 - geocells[geocells["country_iso2"] == "JP"].iloc[0]["centroid_lat"], abs=1e-4)
