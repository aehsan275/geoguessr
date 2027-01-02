import numpy as np
import pandas as pd

from instinct.geo_targets import load_geocell_table
from instinct.knn_retrieval import _score_ensemble_knn_probs, blend_knn_logits, tune_and_eval_knn


def test_blend_knn_logits_zero_and_positive_beta():
    logits = np.array([[2.0, 0.0, 0.0, -1.0]], dtype=np.float64)
    sims = np.array([[0.95, 0.90, 0.10]], dtype=np.float64)
    gids = np.array([[2, 2, 0]], dtype=np.int64)

    lp0 = blend_knn_logits(logits, sims, gids, num_geocells=4, beta=0.0, tau_sim=0.05)
    assert int(np.argmax(lp0[0])) == 0

    lp_pos = blend_knn_logits(logits, sims, gids, num_geocells=4, beta=1.5, tau_sim=0.05)
    assert int(np.argmax(lp_pos[0])) == 2


def test_tune_and_eval_knn_with_mock_index(tmp_path):
    import io
    import json
    import tarfile

    import torch
    from PIL import Image

    from instinct.active_zoom import ActiveZoomConfig, build_active_zoom_model
    from instinct.model import InstinctConfig, build_instinct_model

    geocells_path = tmp_path / "geocells.parquet"
    pd.DataFrame(
        {
            "geocell_id": [0, 1, 2, 3],
            "country_iso2": ["CA", "US", "FR", "JP"],
            "region_name": ["ON", "NY", "IDF", "TYO"],
            "centroid_lat": [43.4, 40.7, 48.8, 35.6],
            "centroid_lon": [-80.5, -74.0, 2.3, 139.7],
        }
    ).to_parquet(geocells_path, index=False)
    table = load_geocell_table(geocells_path)

    tar_path = tmp_path / "val.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i in range(4):
            img = Image.new("RGB", (64, 64), color=(50 * i, 100, 150))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            jb = buf.getvalue()
            ti = tarfile.TarInfo(f"v_{i}.jpg")
            ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))
            mb = json.dumps({"id": f"v_{i}", "latitude": 48.8, "longitude": 2.3, "country_iso2": "FR", "geocell_id": 2, "dlat": 0.0, "dlon": 0.0}).encode("utf-8")
            tm = tarfile.TarInfo(f"v_{i}.json")
            tm.size = len(mb)
            tf.addfile(tm, io.BytesIO(mb))

    cfg = InstinctConfig(backbone_name="vit_tiny_patch16_224", num_geocells=4, num_countries=4, grad_checkpointing=False)
    base = build_instinct_model(cfg, pretrained=False)
    az = build_active_zoom_model(base, ActiveZoomConfig())
    az.eval()

    class _MockIndex:
        def search(self, vecs, k):
            n = len(vecs)
            sims = np.tile(np.linspace(0.9, 0.1, k, dtype=np.float32), (n, 1))
            idx = np.zeros((n, k), dtype=np.int64)
            idx[:, :4] = 2
            return sims, idx

    meta_gids = np.array([2, 2, 2, 2], dtype=np.int32)
    report = tune_and_eval_knn(
        az, _MockIndex(), meta_gids, table, tar_path, test_tar=tar_path, batch_size=2, device="cpu", image_size=224,
        decode_mode="bayes", temperature=0.85, ensemble_model=az, ensemble_image_size=224, ensemble_is_az=True,
    )
    assert report["decode_mode"] == "bayes"
    assert report["image_size"] == 224
    assert "best_knn_cfg" in report
    assert "best_ensemble_knn_cfg" in report
    assert "val" in report and "test" in report
    assert report["val"]["ensemble_bayes"]["count"] == 4
    assert report["val"]["ensemble_knn_bayes"]["count"] == 4
    assert report["test"]["overview_knn"]["count"] == 4
    assert report["test"]["ensemble_knn_bayes"]["count"] == 4


def test_score_ensemble_knn_probs_blends_models_and_neighbors(tmp_path):
    geocells_path = tmp_path / "geocells.parquet"
    pd.DataFrame(
        {
            "geocell_id": [0, 1, 2],
            "country_iso2": ["CA", "FR", "JP"],
            "region_name": ["ON", "IDF", "TYO"],
            "centroid_lat": [43.4, 48.8, 35.6],
            "centroid_lon": [-80.5, 2.3, 139.7],
        }
    ).to_parquet(geocells_path, index=False)
    table = load_geocell_table(geocells_path)

    logits_a = np.array([[0.0, 3.0, 0.0]], dtype=np.float64)
    logits_b = np.array([[0.0, 3.0, 0.0]], dtype=np.float64)
    offs = np.zeros((1, 2), dtype=np.float64)
    sims = np.array([[0.99, 0.98]], dtype=np.float64)
    nbr_gids = np.array([[2, 2]], dtype=np.int64)
    metas = [{"id": "s0", "latitude": 35.6, "longitude": 139.7, "country_iso2": "JP"}]

    m_no_knn = _score_ensemble_knn_probs(
        logits_a, offs, logits_b, offs, sims, nbr_gids, metas, table,
        weight_b=0.5, beta=0.0, tau_sim=0.1, top_k=2, temp=0.85, decode_mode="bayes",
    )
    m_with_knn = _score_ensemble_knn_probs(
        logits_a, offs, logits_b, offs, sims, nbr_gids, metas, table,
        weight_b=0.5, beta=1.5, tau_sim=0.1, top_k=2, temp=0.85, decode_mode="bayes",
    )
    assert m_with_knn["mean_score_5000"] > m_no_knn["mean_score_5000"]
    assert m_with_knn["country_acc"] == 1.0
