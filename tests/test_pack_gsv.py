import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from data.dataset import make_torch_dataloader
from data.pack_gsv import (
    assign_panoid_bucket,
    build_val_exclusion_index,
    extract_jpeg_bytes,
    filter_non_leaking_rows,
    pack_gsv_splits,
    select_evenly_spaced_files,
)


def _fake_jpeg_bytes(color: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_geocells_parquet(path: Path) -> None:
    df = pd.DataFrame(
        {
            "geocell_id": [0, 1],
            "country_iso2": ["US", "JP"],
            "region_name": ["New York", "Tokyo"],
            "centroid_lat": [40.7128, 35.6762],
            "centroid_lon": [-74.0060, 139.6503],
        }
    )
    df.to_parquet(path, index=False)


def test_filter_non_leaking_rows_drops_panoid_and_nearby_coords() -> None:
    val_panoids, val_tree = build_val_exclusion_index(
        np.array([40.7128]), np.array([-74.0060]), ["pano_val_0"]
    )
    df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "panoid": ["pano_val_0", "pano_near", "pano_far"],
            "latitude": [41.0000, 40.7140, 35.6762],  # b is ~0.13 km from val
            "longitude": [-74.0000, -74.0060, 139.6503],
        }
    )
    clean, stats = filter_non_leaking_rows(df, val_panoids, val_tree, min_km=1.0)
    assert list(clean["image_id"]) == ["c"]
    assert stats["dropped_panoid"] == 1
    assert stats["dropped_spatial"] == 1
    assert stats["min_val_km"] > 1000.0


def test_assign_panoid_bucket_is_deterministic_across_headings() -> None:
    buckets = [assign_panoid_bucket("ITgDEtg6oqK4XyzGzKlYHg") for _ in range(4)]
    assert len(set(buckets)) == 1
    assert buckets[0] in ("train", "oof")


def test_extract_jpeg_bytes_and_select_evenly_spaced() -> None:
    jpg = _fake_jpeg_bytes()
    assert extract_jpeg_bytes({"bytes": jpg, "path": "x.jpg"}) == jpg
    assert extract_jpeg_bytes(Image.new("RGB", (32, 32))) is not None
    assert extract_jpeg_bytes(b"not-an-image") is None
    picked = select_evenly_spaced_files([f"f_{i:03d}.parquet" for i in range(10)], max_files=4)
    assert picked == ["f_000.parquet", "f_003.parquet", "f_006.parquet", "f_009.parquet"]


def test_pack_gsv_splits_end_to_end_with_mocked_hf(tmp_path: Path, monkeypatch) -> None:
    geocells_path = tmp_path / "geocells.parquet"
    _make_geocells_parquet(geocells_path)
    jpg = _fake_jpeg_bytes()

    # Find deterministic OOF and train panoids for synthetic test
    oof_pid = next(f"pid_{i}" for i in range(200) if assign_panoid_bucket(f"pid_{i}") == "oof")
    train_pid = next(f"pid_{i}" for i in range(200) if assign_panoid_bucket(f"pid_{i}") == "train")

    def _make_df(rows: list[dict], include_subdiv: bool) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if include_subdiv:
            df["subdivision"] = ["NY"] * len(df)
        return df

    world_val = _make_df(
        [{"image_id": "wv0", "panoid": "val_w0", "latitude": 40.71, "longitude": -74.00, "country_code": "US", "image": {"bytes": jpg}}],
        False,
    )
    acw_val = _make_df(
        [{"image_id": "av0", "panoid": "val_a0", "latitude": 35.67, "longitude": 139.65, "country_code": "JP", "image": {"bytes": jpg}}],
        True,
    )
    world_tr = _make_df(
        [
            {"image_id": "wt_leak", "panoid": "val_w0", "latitude": 41.5, "longitude": -74.5, "country_code": "US", "image": {"bytes": jpg}},
            {"image_id": "wt_ok", "panoid": train_pid, "latitude": 41.8, "longitude": -74.8, "country_code": "US", "image": {"bytes": jpg}},
            {"image_id": "wo_ok", "panoid": oof_pid, "latitude": 42.1, "longitude": -75.1, "country_code": "US", "image": {"bytes": jpg}},
        ],
        False,
    )
    acw_tr = _make_df(
        [
            {"image_id": "at_ok", "panoid": train_pid + "_acw", "latitude": 36.2, "longitude": 140.1, "country_code": "JP", "image": {"bytes": jpg}},
        ],
        True,
    )

    monkeypatch.setattr(
        "data.pack_gsv._list_repo_parquets",
        lambda repo_id, prefix: [f"{prefix}00000.parquet"],
    )
    monkeypatch.setattr(
        "data.pack_gsv._download_repo_parquet",
        lambda repo_id, filename, cache_dir: Path(f"{repo_id}|{filename}"),
    )

    def _fake_load(p: Path) -> pd.DataFrame:
        key = str(p).replace("\\", "/")
        if "world" in key and "val" in key:
            return world_val
        if "acw" in key and "val" in key:
            return acw_val
        if "world" in key:
            return world_tr
        return acw_tr

    monkeypatch.setattr("data.pack_gsv._load_parquet_df", _fake_load)

    out_dir = tmp_path / "shards_gsv"
    manifest = pack_gsv_splits(
        geocells_path=geocells_path,
        out_dir=out_dir,
        world_max_train=10,
        acw_max_train=10,
        oof_max=10,
        num_train_shards=2,
        num_oof_shards=2,
        min_val_km=1.0,
    )
    assert manifest["val_counts"] == {"world_gsv": 1, "acw_gsv": 1}
    assert manifest["panoid_overlap_train_val"] == 0
    assert manifest["panoid_overlap_train_oof"] == 0
    assert manifest["panoid_overlap_oof_val"] == 0
    assert manifest["dropped_panoid_total"] == 1
    assert manifest["min_val_km_verified"] >= 1.0

    # Verify generated .tar works seamlessly with make_torch_dataloader
    loader = make_torch_dataloader([out_dir / "world_gsv_val_3000.tar"], batch_size=1, train=False, num_workers=0)
    batch = next(iter(loader))
    assert batch["images"].shape == (1, 3, 384, 384)
    assert batch["geocell_ids"].tolist() == [0]


def test_filter_hard_priority_rows():
    import numpy as np
    from data.pack_gsv import filter_hard_priority_rows

    df = pd.DataFrame(
        {
            "country_code": ["AR", "ZA", "FR", "DE", "US", "ES", "LK", "JP"],
            "panoid": [f"p{i}" for i in range(8)],
        }
    )
    kept = filter_hard_priority_rows(df, common_keep_prob=0.0, rng=np.random.default_rng(7))
    assert kept["country_code"].tolist() == ["AR", "ZA", "LK"]
