from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from infra import gcs as gcs_mod
from instinct.geo_targets import GeocellTable
from instinct.knn_retrieval import _score_blended, blend_knn_logits
from instinct.train_active_zoom import _encode_deduped_crops


def test_upload_files_batch_and_async(tmp_path: Path, monkeypatch):
    f1 = tmp_path / "a.tar"
    f2 = tmp_path / "b.tar"
    f1.write_bytes(b"123")
    f2.write_bytes(b"456")

    calls = []

    def _fake_run(cmd, check=False, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gcs_mod, "gcloud_bin", lambda: "gcloud")
    monkeypatch.setattr(gcs_mod.subprocess, "run", _fake_run)

    n = gcs_mod.upload_files_batch([f1, f2, tmp_path / "missing.tar"], "gs://bucket/dir", unlink=True)
    assert n == 2
    assert not f1.exists() and not f2.exists()
    assert calls[0][:3] == ["gcloud", "storage", "cp"]
    assert calls[0][-1] == "gs://bucket/dir/"

    f3 = tmp_path / "c.pt"
    f3.write_bytes(b"ckpt")
    up = gcs_mod.AsyncGCSUploader()
    up.submit(f3, "gs://bucket/ckpts")
    up.close()
    assert len(calls) == 2


def test_encode_deduped_crops_equivalence():
    class _Model:
        def __init__(self):
            self.called_bsz = 0

        def encode_crop(self, t):
            self.called_bsz = int(t.shape[0])
            return t.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1).repeat(1, 4)

    imgs = [Image.new("RGB", (64, 64), color=(10, 20, 30)), Image.new("RGB", (64, 64), color=(200, 100, 50))]
    items = [(0, 0, 5), (0, 1, 5), (1, 0, 12), (0, 2, 5)]
    m = _Model()
    out = _encode_deduped_crops(m, imgs, items, image_size=32, device="cpu", use_bf16=False)
    assert m.called_bsz == 2
    assert out.shape == (4, 4)
    assert torch.allclose(out[0], out[1])
    assert torch.allclose(out[0], out[3])


def test_blend_knn_logits_temp_and_spatial_refine():
    logits = np.array([[0.0, 4.0]], dtype=np.float64)
    sims = np.array([[0.9, 0.8]], dtype=np.float64)
    gids = np.array([[1, 1]], dtype=np.int64)
    blended_cold = blend_knn_logits(logits, sims, gids, num_geocells=2, beta=0.5, tau_sim=0.1, temp=0.5)
    blended_warm = blend_knn_logits(logits, sims, gids, num_geocells=2, beta=0.5, tau_sim=0.1, temp=2.0)
    assert (blended_cold[0, 1] - blended_cold[0, 0]) > (blended_warm[0, 1] - blended_warm[0, 0])

    table = GeocellTable(
        geocell_ids=np.array([0, 1], dtype=np.int64),
        centroid_lats=np.array([0.0, 40.0], dtype=np.float64),
        centroid_lons=np.array([0.0, 10.0], dtype=np.float64),
        country_iso2=["US", "IT"],
        region_names=["R0", "R1"],
        unique_countries=["IT", "US"],
        geocell_to_country_idx=np.array([1, 0], dtype=np.int64),
    )
    metas = [{"id": "s0", "latitude": 42.0, "longitude": 12.0, "country_iso2": "IT"}]
    base_m = _score_blended(logits, np.zeros((1, 2)), sims, gids, metas, table, beta=0.5, tau_sim=0.1, top_k=2)
    ref_m = _score_blended(
        logits, np.zeros((1, 2)), sims, gids, metas, table, beta=0.5, tau_sim=0.1, top_k=2,
        alpha_coord=0.5, nbr_lats=np.array([[42.0, 42.0]]), nbr_lons=np.array([[12.0, 12.0]]),
    )
    assert ref_m["mean_score_5000"] > base_m["mean_score_5000"]
