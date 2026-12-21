import io
import json
import tarfile
import zipfile

import pandas as pd
from PIL import Image
import pytest

from data.pack_images import (
    load_split_lookup,
    pack_dual_train_shards,
    pack_eval_shards,
    pack_train_shards,
    pack_zips_to_tar,
)
from infra.budget import BudgetExceededError, BudgetWatchdog


def _jpeg_bytes(color: tuple[int, int, int], size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_split_parquet(path, ids: list[str]) -> None:
    df = pd.DataFrame(
        {
            "id": ids,
            "latitude": [43.47 + i for i in range(len(ids))],
            "longitude": [-80.54 - i for i in range(len(ids))],
            "country_iso2": ["CA"] * len(ids),
            "geocell_id": [10 + i for i in range(len(ids))],
            "dlat": [0.01] * len(ids),
            "dlon": [-0.02] * len(ids),
            "region": ["Ontario"] * len(ids),
        }
    )
    df.to_parquet(path, index=False)


def test_pack_zips_preserves_native_jpeg_and_skips_corrupt(tmp_path):
    parquet_path = tmp_path / "split.parquet"
    _make_split_parquet(parquet_path, ["100", "101", "102"])
    lookup = load_split_lookup(parquet_path)

    raw_100 = _jpeg_bytes((255, 0, 0), size=(80, 60))
    raw_101 = _jpeg_bytes((0, 255, 0), size=(120, 90))
    raw_extra = _jpeg_bytes((0, 0, 255))

    zip_a = tmp_path / "00.zip"
    with zipfile.ZipFile(zip_a, "w") as zf:
        zf.writestr("nested/100.jpg", raw_100)
        zf.writestr("nested/999.jpg", raw_extra)  # not in split
        zf.writestr("nested/102.jpg", b"not-a-jpeg")  # corrupt

    zip_b = tmp_path / "01.zip"
    with zipfile.ZipFile(zip_b, "w") as zf:
        zf.writestr("100.jpg", raw_extra)  # duplicate ID should be skipped
        zf.writestr("101.jpg", raw_101)

    out_tar = tmp_path / "packed.tar"
    stats = pack_zips_to_tar([zip_a, zip_b], lookup, out_tar)
    assert stats["written"] == 2
    assert stats["skipped_corrupt"] == 1
    assert out_tar.exists() and not (tmp_path / "packed.tar.part").exists()

    with tarfile.open(out_tar, "r") as tf:
        members = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    assert set(members) == {"100.jpg", "100.json", "101.jpg", "101.json"}
    assert members["100.jpg"] == raw_100
    assert members["101.jpg"] == raw_101
    assert json.loads(members["101.json"])["geocell_id"] == 11


def test_pack_eval_and_resumable_train_shards(tmp_path, monkeypatch):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    _make_split_parquet(splits_dir / "val_200.parquet", ["v1"])
    _make_split_parquet(splits_dir / "test_5000.parquet", ["t1", "t2"])
    _make_split_parquet(splits_dir / "train_1m.parquet", ["tr1", "tr2"])

    zips_dir = tmp_path / "mock_zips"
    zips_dir.mkdir()
    with zipfile.ZipFile(zips_dir / "test_00.zip", "w") as zf:
        zf.writestr("v1.jpg", _jpeg_bytes((10, 20, 30)))
        zf.writestr("t1.jpg", _jpeg_bytes((40, 50, 60)))
    with zipfile.ZipFile(zips_dir / "test_01.zip", "w") as zf:
        zf.writestr("t2.jpg", _jpeg_bytes((70, 80, 90)))
    with zipfile.ZipFile(zips_dir / "train_00.zip", "w") as zf:
        zf.writestr("tr1.jpg", _jpeg_bytes((100, 110, 120)))
    with zipfile.ZipFile(zips_dir / "train_01.zip", "w") as zf:
        zf.writestr("tr2.jpg", _jpeg_bytes((130, 140, 150)))

    monkeypatch.setattr(
        "data.pack_images.download_osv5m_zip",
        lambda split, idx, work_dir: zips_dir / f"{split}_{idx:02d}.zip",
    )

    out_dir = tmp_path / "shards"
    eval_manifest = pack_eval_shards(splits_dir, out_dir, tmp_path / "work", keep_zips=True, num_test_zips=2)
    assert eval_manifest["val_200"]["written"] == 1
    assert eval_manifest["test_5000"]["written"] == 2

    # Pre-create shard 00 to verify resumable skip on shard 00 while packing shard 01
    existing = out_dir / "train_1m_00.tar"
    existing.write_bytes(b"already-packed")
    train_manifest = pack_train_shards(splits_dir, out_dir, tmp_path / "work", start=0, end=2, keep_zips=True)
    assert train_manifest["shards"]["00"]["status"] == "skipped_existing"
    assert train_manifest["shards"]["01"]["status"] == "packed"
    assert train_manifest["written_in_run"] == 1

    # Custom split_name support
    _make_split_parquet(splits_dir / "detective_oof.parquet", ["tr1"])
    oof_manifest = pack_train_shards(
        splits_dir, out_dir, tmp_path / "work", start=0, end=1, keep_zips=True, split_name="detective_oof"
    )
    assert oof_manifest["written_in_run"] == 1
    assert (out_dir / "detective_oof_00.tar").exists()
    assert (out_dir / "detective_oof_pack_manifest.json").exists()


def test_pack_train_parallel_gcs_skip_and_budget_abort(tmp_path, monkeypatch):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    _make_split_parquet(splits_dir / "train_1m.parquet", ["tr0", "tr1", "tr2"])

    zips_dir = tmp_path / "mock_zips"
    zips_dir.mkdir()
    for idx in range(3):
        with zipfile.ZipFile(zips_dir / f"train_{idx:02d}.zip", "w") as zf:
            zf.writestr(f"tr{idx}.jpg", _jpeg_bytes((50 * idx, 100, 150)))

    monkeypatch.setattr(
        "data.pack_images.download_osv5m_zip",
        lambda split, idx, work_dir: zips_dir / f"{split}_{idx:02d}.zip",
    )
    uploaded = []
    monkeypatch.setattr("data.pack_images._list_remote_shards", lambda gcs_dir: {"train_1m_00.tar"})
    monkeypatch.setattr("data.pack_images._upload_to_gcs", lambda local_path, gcs_dir: uploaded.append(local_path.name))

    out_dir = tmp_path / "shards_gcs"
    manifest = pack_train_shards(
        splits_dir,
        out_dir,
        tmp_path / "work",
        start=0,
        end=3,
        keep_zips=True,
        workers=2,
        gcs_out="gs://bucket/shards",
        delete_local_after_upload=True,
    )
    assert manifest["shards"]["00"]["status"] == "skipped_remote"
    assert manifest["shards"]["01"]["status"] == "packed"
    assert manifest["shards"]["02"]["status"] == "packed"
    assert set(uploaded) == {"train_1m_01.tar", "train_1m_02.tar"}
    assert not (out_dir / "train_1m_01.tar").exists()

    now = [0.0]

    def clock():
        now[0] += 3600.0
        return now[0]

    wd = BudgetWatchdog(hourly_usd=1.25, prior_spend_cad=0.0, run_cap_cad=1.0, clock=clock)
    with pytest.raises(BudgetExceededError):
        pack_train_shards(splits_dir, tmp_path / "shards_abort", tmp_path / "work", start=0, end=2, keep_zips=True, watchdog=wd)
    aborted_manifest = json.loads((tmp_path / "shards_abort" / "train_pack_manifest.json").read_text(encoding="utf-8"))
    assert aborted_manifest["aborted_for_budget"] is True


def test_pack_dual_train_shards_single_download_and_remote_skip(tmp_path, monkeypatch):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    _make_split_parquet(splits_dir / "train_extra_1m5.parquet", ["e0", "e1", "e2"])
    _make_split_parquet(splits_dir / "detective_oof.parquet", ["o0", "o1", "o2"])

    zips_dir = tmp_path / "mock_zips"
    zips_dir.mkdir()
    for idx in range(3):
        with zipfile.ZipFile(zips_dir / f"train_{idx:02d}.zip", "w") as zf:
            zf.writestr(f"e{idx}.jpg", _jpeg_bytes((10 + 40 * idx, 50, 90)))
            zf.writestr(f"o{idx}.jpg", _jpeg_bytes((20 + 40 * idx, 90, 50)))

    downloads = []

    def _fake_download(split, idx, work_dir):
        downloads.append(idx)
        return zips_dir / f"{split}_{idx:02d}.zip"

    monkeypatch.setattr("data.pack_images.download_osv5m_zip", _fake_download)

    def _fake_list_remote(gcs_dir):
        if "2m5" in gcs_dir:
            return {"train_extra_1m5_00.tar"}
        return set()

    uploaded = []
    monkeypatch.setattr("data.pack_images._list_remote_shards", _fake_list_remote)
    monkeypatch.setattr(
        "data.pack_images._upload_to_gcs",
        lambda local_path, gcs_dir: uploaded.append((gcs_dir, local_path.name)),
    )

    out_dir = tmp_path / "shards_dual"
    manifest = pack_dual_train_shards(
        splits_dir,
        out_dir,
        tmp_path / "work",
        start=0,
        end=3,
        keep_zips=True,
        workers=1,
        split_name="train_extra_1m5",
        gcs_out="gs://bucket/shards_2m5",
        extra_split_name="detective_oof",
        extra_gcs_out="gs://bucket/shards_oof",
        oof_start=1,
        oof_end=2,
        delete_local_after_upload=True,
    )
    # idx 0 is skipped completely because primary is remote and 0 is outside oof_start..oof_end
    assert downloads == [1, 2]
    assert manifest["written_primary"] == 2
    assert manifest["written_extra"] == 1
    assert set(uploaded) == {
        ("gs://bucket/shards_2m5", "train_extra_1m5_01.tar"),
        ("gs://bucket/shards_oof", "detective_oof_01.tar"),
        ("gs://bucket/shards_2m5", "train_extra_1m5_02.tar"),
    }

