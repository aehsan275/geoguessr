import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from data.dataset import iter_tar_samples, iter_transformed_batches, partition_shards_for_worker
from data.transforms import SIGLIP_IMAGE_SIZE
from instinct.smoke_test import main as smoke_main
from instinct.smoke_test import run_smoke_test


def _write_synthetic_tar(path, ids: list[str], geocell_offset: int = 0) -> None:
    with tarfile.open(path, "w") as tf:
        for i, img_id in enumerate(ids):
            buf = io.BytesIO()
            Image.new("RGB", (480, 320), ((30 * i) % 255, 100, 180)).save(buf, format="JPEG")
            jpg_bytes = buf.getvalue()
            meta = {
                "id": img_id,
                "latitude": 43.0 + 0.1 * i,
                "longitude": -80.0 - 0.1 * i,
                "country_iso2": "CA",
                "geocell_id": geocell_offset + i,
                "dlat": 0.01 * i,
                "dlon": -0.01 * i,
                "region": "Ontario",
            }
            meta_bytes = json.dumps(meta).encode("utf-8")
            for name, payload in ((f"{img_id}.jpg", jpg_bytes), (f"{img_id}.json", meta_bytes)):
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


def test_iter_tar_samples_and_shuffle_buffer(tmp_path):
    tar_a = tmp_path / "a.tar"
    tar_b = tmp_path / "b.tar"
    _write_synthetic_tar(tar_a, ["id0", "id1", "id2"], geocell_offset=0)
    _write_synthetic_tar(tar_b, ["id3", "id4"], geocell_offset=10)

    ordered = [meta["id"] for _, meta in iter_tar_samples([tar_a, tar_b])]
    assert ordered == ["id0", "id1", "id2", "id3", "id4"]

    shuf_1 = [meta["id"] for _, meta in iter_tar_samples([tar_a, tar_b], shuffle_shards=True, shuffle_buffer=3, seed=9)]
    shuf_2 = [meta["id"] for _, meta in iter_tar_samples([tar_a, tar_b], shuffle_shards=True, shuffle_buffer=3, seed=9)]
    assert shuf_1 == shuf_2
    assert set(shuf_1) == set(ordered)


def test_iter_transformed_batches_shapes_and_alignment(tmp_path):
    tar_path = tmp_path / "eval.tar"
    _write_synthetic_tar(tar_path, ["a", "b", "c", "d", "e"], geocell_offset=100)

    batches = list(iter_transformed_batches([tar_path], batch_size=2, train=False))
    assert [len(b["ids"]) for b in batches] == [2, 2, 1]
    assert batches[0]["images"].shape == (2, 3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE)
    assert batches[0]["images"].dtype == np.float32
    assert batches[0]["geocell_ids"].tolist() == [100, 101]
    assert batches[2]["ids"] == ["e"]
    assert batches[2]["geocell_ids"].tolist() == [104]


def test_smoke_test_cpu_on_synthetic_shards(tmp_path):
    _write_synthetic_tar(tmp_path / "val_200.tar", ["v0", "v1"], geocell_offset=5)
    _write_synthetic_tar(tmp_path / "train_1m_00.tar", ["t0", "t1", "t2", "t3"], geocell_offset=20)
    report = run_smoke_test(tmp_path, batch_size=2, num_batches=2, device="cpu", num_workers=0)
    assert report["device"] == "cpu"
    assert report["batches"] == 2
    assert report["images"] == 4
    assert report["imgs_per_sec"] > 0.0


def test_smoke_test_falls_back_to_test_5000_and_writes_json(tmp_path):
    _write_synthetic_tar(tmp_path / "val_200.tar", ["v0", "v1"], geocell_offset=5)
    _write_synthetic_tar(tmp_path / "test_5000.tar", ["te0", "te1", "te2", "te3"], geocell_offset=30)
    out_json = tmp_path / "report.json"
    smoke_main(["--shards-dir", str(tmp_path), "--batch-size", "2", "--num-batches", "2", "--num-workers", "0", "--device", "cpu", "--out-json", str(out_json)])
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["batches"] == 2
    assert saved["images"] == 4


def test_partition_shards_for_worker_covers_all_and_varies_by_seed():
    shards = [Path(f"s_{i:02d}.tar") for i in range(12)]
    w0 = partition_shards_for_worker(shards, 0, 3, shuffle=True, seed=10)
    w1 = partition_shards_for_worker(shards, 1, 3, shuffle=True, seed=10)
    w2 = partition_shards_for_worker(shards, 2, 3, shuffle=True, seed=10)
    assert len(w0) == len(w1) == len(w2) == 4
    assert set(w0) | set(w1) | set(w2) == set(shards)
    assert not (set(w0) & set(w1))

    w0_next = partition_shards_for_worker(shards, 0, 3, shuffle=True, seed=11)
    assert w0_next != w0


