import numpy as np
import pandas as pd

from data.prepare_splits import (
    build_oof_split_from_frames,
    build_phase2d_splits_from_frames,
    build_splits_from_frames,
)


def _make_synthetic_frames():
    rng = np.random.default_rng(7)
    train_rows = []
    test_rows = []
    centers = {
        "US": (40.0, -95.0),
        "FR": (47.0, 2.0),
        "JP": (36.0, 138.0),
        "BR": (-14.0, -51.0),
        "KE": (0.2, 37.9),
    }

    idx = 0
    for country, (clat, clon) in centers.items():
        n_train = 300 if country == "US" else 120
        for _ in range(n_train):
            train_rows.append(
                {
                    "id": f"tr_{idx}",
                    "latitude": clat + rng.uniform(-1.5, 1.5),
                    "longitude": clon + rng.uniform(-1.5, 1.5),
                    "country": "USA" if country == "US" else country,
                    "region": f"{country}_reg",
                }
            )
            idx += 1

        # Far-away test points (>= 50 km away from train box)
        for j in range(40):
            test_rows.append(
                {
                    "id": f"te_{country}_{j}",
                    "latitude": clat + 5.0 + rng.uniform(-0.5, 0.5),
                    "longitude": clon + 5.0 + rng.uniform(-0.5, 0.5),
                    "country": country,
                    "region": f"{country}_test",
                }
            )

    # Inject 2 leaky test points: one exact coordinate copy of tr_0, one invalid lat
    test_rows.append(
        {
            "id": "te_leaky",
            "latitude": train_rows[0]["latitude"],
            "longitude": train_rows[0]["longitude"],
            "country": "US",
            "region": "US_reg",
        }
    )
    test_rows.append(
        {
            "id": "te_bad_lat",
            "latitude": 120.0,
            "longitude": 10.0,
            "country": "US",
            "region": "US_reg",
        }
    )
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)


def test_build_splits_stratification_and_leakage_filter():
    train_df, test_df = _make_synthetic_frames()
    splits, geocells, manifest = build_splits_from_frames(
        train_df,
        test_df,
        train_size=400,
        val_size=20,
        test_size=60,
        frontier_size=15,
        total_cells=12,
        min_cell_size=20,
        min_sep_km=1.0,
        seed=42,
    )

    train_s = splits["train_1m"]
    val_s = splits["val_200"]
    test_s = splits["test_5000"]

    assert len(train_s) == 400
    assert len(val_s) == 20
    assert len(test_s) == 60
    assert int(test_s["is_frontier_100"].sum()) == 15
    assert len(geocells) == 12

    assert set(train_s["id"]).isdisjoint(test_s["id"])
    assert set(train_s["id"]).isdisjoint(val_s["id"])
    assert set(test_s["id"]).isdisjoint(val_s["id"])
    assert "te_leaky" not in set(test_s["id"])
    assert "te_leaky" not in set(val_s["id"])
    assert "te_bad_lat" not in set(test_s["id"])
    assert manifest["dropped_leakage_rows"] == 1
    assert manifest["leakage_km"]["min"] >= 1.0


def test_build_oof_split_disjoint_and_leakage_filtered():
    train_df, test_df = _make_synthetic_frames()
    splits, geocells, _ = build_splits_from_frames(
        train_df,
        test_df,
        train_size=200,
        val_size=20,
        test_size=40,
        frontier_size=10,
        total_cells=12,
        min_cell_size=20,
        min_sep_km=1.0,
        seed=42,
    )
    oof_df, summary = build_oof_split_from_frames(
        train_df,
        splits["train_1m"],
        splits["val_200"],
        splits["test_5000"],
        geocells,
        oof_size=150,
        max_per_country=60,
        min_eval_km=1.0,
        seed=99,
    )
    assert len(oof_df) == 150
    assert summary["overlap_with_existing"] == 0
    assert summary["min_eval_km"] >= 1.0
    assert set(oof_df["id"]).isdisjoint(set(splits["train_1m"]["id"]))
    assert set(oof_df["id"]).isdisjoint(set(splits["val_200"]["id"]))
    assert set(oof_df["id"]).isdisjoint(set(splits["test_5000"]["id"]))
    assert {"geocell_id", "dlat", "dlon"}.issubset(oof_df.columns)


def test_build_phase2d_splits_disjoint_and_12k_cells():
    train_df, test_df = _make_synthetic_frames()
    splits, geocells, _ = build_splits_from_frames(
        train_df,
        test_df,
        train_size=200,
        val_size=20,
        test_size=40,
        frontier_size=10,
        total_cells=12,
        min_cell_size=20,
        min_sep_km=1.0,
        seed=42,
    )
    oof_df, _ = build_oof_split_from_frames(
        train_df,
        splits["train_1m"],
        splits["val_200"],
        splits["test_5000"],
        geocells,
        oof_size=100,
        max_per_country=40,
        min_eval_km=1.0,
        seed=99,
    )
    extra_df, cells_24, manifest = build_phase2d_splits_from_frames(
        train_df,
        splits["train_1m"],
        oof_df,
        splits["val_200"],
        splits["test_5000"],
        extra_train_size=120,
        total_cells=24,
        min_cell_size=10,
        min_eval_km=1.0,
        seed=242,
    )
    assert len(extra_df) == 120
    assert len(cells_24) == 24
    assert manifest["overlap"] == 0
    assert manifest["min_eval_km"] >= 1.0
    assert set(extra_df["id"]).isdisjoint(set(splits["train_1m"]["id"]))
    assert set(extra_df["id"]).isdisjoint(set(oof_df["id"]))
    assert set(extra_df["id"]).isdisjoint(set(splits["val_200"]["id"]))
    assert set(extra_df["id"]).isdisjoint(set(splits["test_5000"]["id"]))
    assert extra_df["geocell_id"].max() < 24
