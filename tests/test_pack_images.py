import io
import json
import tarfile
import zipfile

import pandas as pd
from PIL import Image

from data.pack_images import load_split_lookup, pack_zips_to_tar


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
