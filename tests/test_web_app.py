import io
import json
from pathlib import Path
import tarfile
import threading
from types import SimpleNamespace
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest
import torch

from instinct.active_zoom import ZOOM_ACTION_GRID
from instinct.geo_targets import GeocellTable
from serve.validate_photo import MAX_PHOTO_BYTES, PhotoValidationError, validate_uploaded_photo
from serve.web_app import GeoGuessrWebState, create_server


def _noisy_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (256, 256), with_exif: bool = False) -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    save_kwargs: dict = {}
    if with_exif:
        exif = Image.Exif()
        exif[0x010F] = "TestCamera"
        save_kwargs["exif"] = exif.tobytes()
    im.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_validate_uploaded_photo_accepts_valid_formats_and_strips_exif() -> None:
    for fmt in ("JPEG", "PNG", "WEBP"):
        raw = _noisy_image_bytes(fmt=fmt, size=(256, 256), with_exif=(fmt == "JPEG"))
        clean_img, meta = validate_uploaded_photo(raw, filename=f"test.{fmt.lower()}")
        assert clean_img.mode == "RGB"
        assert clean_img.size == (256, 256)
        assert meta["format"] == fmt
        assert meta["width"] == 256
        assert meta["height"] == 256
        assert meta["exif_stripped"] is True
        assert "exif" not in clean_img.info
        assert len(clean_img.getexif()) == 0


def test_validate_uploaded_photo_rejects_invalid_inputs() -> None:
    with pytest.raises(PhotoValidationError) as exc_empty:
        validate_uploaded_photo(b"")
    assert exc_empty.value.code == "empty_file"

    with pytest.raises(PhotoValidationError) as exc_big:
        validate_uploaded_photo(b"x" * (MAX_PHOTO_BYTES + 1))
    assert exc_big.value.code == "file_too_large"

    gif_bytes = _noisy_image_bytes(fmt="GIF", size=(256, 256))
    with pytest.raises(PhotoValidationError) as exc_fmt:
        validate_uploaded_photo(gif_bytes)
    assert exc_fmt.value.code == "unsupported_format"

    with pytest.raises(PhotoValidationError) as exc_corrupt_text:
        validate_uploaded_photo(b"not an image at all")
    assert exc_corrupt_text.value.code == "corrupt_image"

    valid_jpg = _noisy_image_bytes(fmt="JPEG", size=(256, 256))
    with pytest.raises(PhotoValidationError) as exc_trunc:
        validate_uploaded_photo(valid_jpg[: len(valid_jpg) // 3])
    assert exc_trunc.value.code == "corrupt_image"

    small_png = _noisy_image_bytes(fmt="PNG", size=(64, 64))
    with pytest.raises(PhotoValidationError) as exc_small:
        validate_uploaded_photo(small_png)
    assert exc_small.value.code == "dimensions_too_small"

    extreme_png = _noisy_image_bytes(fmt="PNG", size=(1200, 130))
    with pytest.raises(PhotoValidationError) as exc_ratio:
        validate_uploaded_photo(extreme_png)
    assert exc_ratio.value.code == "extreme_aspect_ratio"

    blank_buf = io.BytesIO()
    Image.new("RGB", (256, 256), (128, 128, 128)).save(blank_buf, format="PNG")
    with pytest.raises(PhotoValidationError) as exc_blank:
        validate_uploaded_photo(blank_buf.getvalue())
    assert exc_blank.value.code == "blank_image"


class _FakeAZModel:
    def __init__(self, num_geocells: int = 5) -> None:
        self.num_geocells = num_geocells
        self.az_config = SimpleNamespace(num_zoom_turns=2)

    def eval(self) -> "_FakeAZModel":
        return self

    def encode_overview(self, ov_t: torch.Tensor) -> dict:
        logits = torch.tensor([[3.0, 1.0, 0.5, 0.2, 0.1][: self.num_geocells]], dtype=torch.float32)
        return {
            "h_ov": torch.zeros((1, 8), dtype=torch.float32),
            "geocell_logits": logits,
            "offsets": torch.zeros((1, 2), dtype=torch.float32),
            "patch_tokens": torch.zeros((1, 4, 8), dtype=torch.float32),
        }

    def policy_logits(self, patch_tokens: torch.Tensor, logits: torch.Tensor, prev_actions=None) -> torch.Tensor:
        out = torch.zeros((1, len(ZOOM_ACTION_GRID)), dtype=torch.float32)
        out[0, 1] = 5.0
        return out

    def step_fuse(self, h_state: torch.Tensor, crop_t: torch.Tensor, box_t: torch.Tensor, mask_t: torch.Tensor) -> dict:
        logits = torch.tensor([[4.0, 1.0, 0.5, 0.2, 0.1][: self.num_geocells]], dtype=torch.float32)
        return {
            "h_fused": h_state,
            "geocell_logits": logits,
            "offsets": torch.zeros((1, 2), dtype=torch.float32),
        }


def _build_fake_table() -> GeocellTable:
    countries = ["US", "JP", "BR", "DE", "AU"]
    unique = sorted(set(countries))
    c2i = {c: i for i, c in enumerate(unique)}
    return GeocellTable(
        geocell_ids=np.arange(5, dtype=np.int64),
        centroid_lats=np.array([37.77, 35.68, -23.55, 52.52, -33.87], dtype=np.float64),
        centroid_lons=np.array([-122.42, 139.69, -46.63, 13.40, 151.21], dtype=np.float64),
        country_iso2=countries,
        region_names=["US-CA", "JP-13", "BR-SP", "DE-BE", "AU-NSW"],
        unique_countries=unique,
        geocell_to_country_idx=np.array([c2i[c] for c in countries], dtype=np.int64),
    )


def _build_round_tar(tar_path: Path) -> None:
    samples = [
        ("s0", 37.77, -122.42, "US", "US-CA"),
        ("s1", 35.68, 139.69, "JP", "JP-13"),
        ("s2", -23.55, -46.63, "BR", "BR-SP"),
        ("s3", 52.52, 13.40, "DE", "DE-BE"),
        ("s4", -33.87, 151.21, "AU", "AU-NSW"),
    ]
    jpg = _noisy_image_bytes(fmt="JPEG", size=(256, 256))
    with tarfile.open(tar_path, "w") as tf:
        for stem, lat, lon, iso2, region in samples:
            ti_jpg = tarfile.TarInfo(f"{stem}.jpg")
            ti_jpg.size = len(jpg)
            tf.addfile(ti_jpg, io.BytesIO(jpg))

            meta_bytes = json.dumps(
                {"id": stem, "latitude": lat, "longitude": lon, "country_iso2": iso2, "region": region}
            ).encode("utf-8")
            ti_json = tarfile.TarInfo(f"{stem}.json")
            ti_json.size = len(meta_bytes)
            tf.addfile(ti_json, io.BytesIO(meta_bytes))


def _http_request(url: str, method: str = "GET", data: bytes | None = None, headers: dict | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _encode_multipart(field_name: str, filename: str, content_type: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = "----GeoGuessrTestBoundary123"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def test_web_app_endpoints_play_and_upload(tmp_path: Path) -> None:
    tar_path = tmp_path / "rounds.tar"
    _build_round_tar(tar_path)
    state = GeoGuessrWebState(
        az_model=_FakeAZModel(),
        table=_build_fake_table(),
        round_tar=tar_path,
        checkpoint_label="fake_ckpt",
        web_html_path=Path("web/index.html"),
        device="cpu",
    )
    server = create_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        status, html_bytes = _http_request(f"{base}/")
        assert status == 200
        html_text = html_bytes.decode("utf-8")
        assert "Play vs AI" in html_text
        assert "Upload Photo" in html_text

        status, health_bytes = _http_request(f"{base}/api/health")
        assert status == 200
        health = json.loads(health_bytes)
        assert health["status"] == "ok"
        assert health["pool_size"] == 5

        status, new_bytes = _http_request(f"{base}/api/game/new", method="POST", data=b"")
        assert status == 200
        game = json.loads(new_bytes)
        assert game["num_rounds"] == 5
        gid = game["game_id"]

        status, img_bytes = _http_request(f"{base}/api/game/{gid}/round/0/image")
        assert status == 200
        with Image.open(io.BytesIO(img_bytes)) as im:
            assert im.size == (256, 256)

        status, bad_guess_bytes = _http_request(
            f"{base}/api/game/{gid}/round/0/guess",
            method="POST",
            data=json.dumps({"lat": 999.0, "lon": 0.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        assert "error" in json.loads(bad_guess_bytes)

        status, guess_bytes = _http_request(
            f"{base}/api/game/{gid}/round/0/guess",
            method="POST",
            data=json.dumps({"lat": 37.77, "lon": -122.42}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        guess_res = json.loads(guess_bytes)
        assert guess_res["scoreboard"]["rounds_completed"] == 1
        assert guess_res["human"]["distance_km"] >= 0.0
        assert 0.0 <= guess_res["human"]["score_5000"] <= 5000.0
        assert 0.0 <= guess_res["ai"]["score_5000"] <= 5000.0

        status, bad_photo_bytes = _http_request(
            f"{base}/api/predict-photo",
            method="POST",
            data=b"not-an-image",
            headers={"Content-Type": "application/octet-stream"},
        )
        assert status == 400
        assert json.loads(bad_photo_bytes)["code"] == "corrupt_image"

        mp_body, mp_ct = _encode_multipart(
            "file", "street.jpg", "image/jpeg", _noisy_image_bytes(fmt="JPEG", size=(256, 256), with_exif=True)
        )
        status, pred_bytes = _http_request(
            f"{base}/api/predict-photo",
            method="POST",
            data=mp_body,
            headers={"Content-Type": mp_ct},
        )
        assert status == 200
        pred_res = json.loads(pred_bytes)
        assert pred_res["validation"]["exif_stripped"] is True
        assert len(pred_res["prediction"]["top5"]) == 5
    finally:
        server.shutdown()
        server.server_close()
