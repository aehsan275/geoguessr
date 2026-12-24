from pathlib import Path

import pytest

import serve.hf_weights as hf_weights


def test_ensure_local_artifacts_uses_existing_without_download(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "best.pt"
    geo = tmp_path / "geocells.parquet"
    ckpt.write_bytes(b"ckpt")
    geo.write_bytes(b"geo")

    called = False

    def _fail_download(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not download when local files exist")

    monkeypatch.setattr(hf_weights, "download_hf_file", _fail_download)
    out_ckpt, out_geo = hf_weights.ensure_local_artifacts(checkpoint=ckpt, geocells=geo)
    assert out_ckpt == ckpt
    assert out_geo == geo
    assert not called


def test_ensure_local_artifacts_downloads_missing_defaults(tmp_path: Path, monkeypatch) -> None:
    default_ckpt = tmp_path / "checkpoints" / "best.pt"
    default_geo = tmp_path / "data" / "geocells_12k.parquet"
    monkeypatch.setattr(hf_weights, "DEFAULT_LOCAL_CHECKPOINT", default_ckpt)
    monkeypatch.setattr(hf_weights, "DEFAULT_LOCAL_GEOCELLS", default_geo)

    calls: list[tuple[str, str, Path, str]] = []

    def _fake_download(repo_id: str, filename: str, dest: Path, repo_type: str = "dataset") -> Path:
        calls.append((repo_id, filename, dest, repo_type))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ok")
        return dest

    monkeypatch.setattr(hf_weights, "download_hf_file", _fake_download)
    out_ckpt, out_geo = hf_weights.ensure_local_artifacts(candidates=(default_ckpt,))
    assert out_ckpt == default_ckpt
    assert out_geo == default_geo
    assert calls == [
        (hf_weights.DEFAULT_HF_REPO_ID, "best.pt", default_ckpt, "model"),
        (hf_weights.DEFAULT_HF_REPO_ID, "geocells_12k.parquet", default_geo, "model"),
    ]


def test_ensure_local_artifacts_errors_when_no_download_or_explicit_missing(tmp_path: Path, monkeypatch) -> None:
    missing_ckpt = tmp_path / "missing.pt"
    missing_geo = tmp_path / "missing.parquet"
    monkeypatch.setattr(hf_weights, "DEFAULT_LOCAL_CHECKPOINT", missing_ckpt)
    monkeypatch.setattr(hf_weights, "DEFAULT_LOCAL_GEOCELLS", missing_geo)

    with pytest.raises(FileNotFoundError):
        hf_weights.ensure_local_artifacts(auto_download=False, candidates=(missing_ckpt,))

    with pytest.raises(FileNotFoundError):
        hf_weights.ensure_local_artifacts(checkpoint=missing_ckpt, geocells=missing_geo, auto_download=True)
