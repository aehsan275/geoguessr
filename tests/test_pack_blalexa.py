import numpy as np
from PIL import Image

from data.pack_blalexa import _RotatingShardWriter, assign_blalexa_bucket, erp_to_rectilinear, iso3_to_iso2


def test_iso3_to_iso2():
    assert iso3_to_iso2("DEU") == "DE"
    assert iso3_to_iso2("BRA") == "BR"
    assert iso3_to_iso2("XKX") == "XK"
    assert iso3_to_iso2("PSE") == "PS"
    assert iso3_to_iso2("TWN") == "TW"


def test_erp_to_rectilinear_orientation_and_wrap():
    # Blue sky on top half, green ground on bottom half, red stripe across the +-180 deg seam.
    w, h = 512, 256
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, :, :] = (0, 0, 255)
    arr[h // 2 :, :, :] = (0, 255, 0)
    arr[:, :8, :] = (255, 0, 0)
    arr[:, -8:, :] = (255, 0, 0)
    erp = Image.fromarray(arr, mode="RGB")

    front = erp_to_rectilinear(erp, yaw_deg=0.0, pitch_deg=0.0, fov_deg=90.0, out_w=128, out_h=128)
    assert front.size == (128, 128)
    f_arr = np.asarray(front)
    # Sky must be at top (y=10) and ground at bottom (y=118)
    assert f_arr[10, 64, 2] > 200 and f_arr[10, 64, 1] < 50
    assert f_arr[118, 64, 1] > 200 and f_arr[118, 64, 2] < 50

    # At yaw=180 deg, the seam stripe at x=0 / x=w-1 must appear centered and continuous.
    back = erp_to_rectilinear(erp, yaw_deg=180.0, pitch_deg=0.0, fov_deg=90.0, out_w=128, out_h=128)
    b_arr = np.asarray(back)
    assert b_arr[64, 63, 0] > 200 and b_arr[64, 64, 0] > 200


def test_assign_blalexa_bucket_is_deterministic_and_disjoint():
    seen = {"val": 0, "oof": 0, "train": 0}
    for i in range(400):
        b1 = assign_blalexa_bucket(f"pano_{i}")
        b2 = assign_blalexa_bucket(f"pano_{i}")
        assert b1 == b2
        seen[b1] += 1
    assert seen["val"] > 0 and seen["oof"] > 0 and seen["train"] > 0


def test_rotating_shard_writer_rotates_cleanly(tmp_path):
    writer = _RotatingShardWriter(tmp_path / "shards", "blalexa_train", max_frames_per_shard=3, gcs_prefix=None)
    dummy = [(0, b"jpg0"), (90, b"jpg90")]
    writer.write_views(dummy, {"id": "p1"})
    writer.write_views(dummy, {"id": "p2"})
    writer.close()
    tars = sorted((tmp_path / "shards").glob("blalexa_train_*.tar"))
    assert len(tars) == 2
    assert writer.shards_closed == 2
    assert writer.total_frames == 4
