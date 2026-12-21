import io
import json
from pathlib import Path
import tarfile

import pandas as pd
from PIL import Image
import pytest
import torch

from instinct.active_zoom import NUM_ZOOM_ACTIONS
from instinct.eval_active_zoom import evaluate_active_zoom_on_tar, load_active_zoom_checkpoint
from instinct.geo_targets import load_geocell_table
from instinct.model import InstinctConfig, build_instinct_model
from instinct.train_active_zoom import compute_grpo_zoom_rewards, parse_args, train_active_zoom


def _write_synthetic_shard_and_geocells(tmp_path: Path, n_samples: int = 4) -> tuple[Path, Path, Path]:
    geocells_path = tmp_path / "geocells.parquet"
    df = pd.DataFrame(
        {
            "geocell_id": list(range(8)),
            "country_iso2": ["CA", "US", "FR", "DE", "JP", "AU", "BR", "ZA"],
            "region_name": ["ON", "NY", "IDF", "BE", "TYO", "NSW", "SP", "GP"],
            "centroid_lat": [43.4, 40.7, 48.8, 52.5, 35.6, -33.8, -23.5, -26.2],
            "centroid_lon": [-80.5, -74.0, 2.3, 13.4, 139.7, 151.2, -46.6, 28.0],
        }
    )
    df.to_parquet(geocells_path, index=False)

    tar_path = tmp_path / "shard_00.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i in range(n_samples):
            img = Image.new("RGB", (128, 128), color=(40 * i, 80, 120))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            jb = buf.getvalue()
            ti = tarfile.TarInfo(f"s_{i}.jpg")
            ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))

            meta = {"id": f"s_{i}", "latitude": 43.4, "longitude": -80.5, "country_iso2": "CA"}
            mb = json.dumps(meta).encode("utf-8")
            tm = tarfile.TarInfo(f"s_{i}.json")
            tm.size = len(mb)
            tf.addfile(tm, io.BytesIO(mb))

    cfg = InstinctConfig(backbone_name="vit_tiny_patch16_224", num_geocells=8, num_countries=8, grad_checkpointing=False)
    model = build_instinct_model(cfg, pretrained=False)
    ckpt_path = tmp_path / "stage1.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, ckpt_path)
    return tar_path, geocells_path, ckpt_path


def test_compute_grpo_zoom_rewards():
    rw = compute_grpo_zoom_rewards([4100.0, 4000.0, 4000.0], [4000.0, 4000.0, 4000.0], [True, True, False], zoom_cost=0.01)
    assert rw[0] == pytest.approx(0.19)
    assert rw[1] == pytest.approx(-0.01)
    assert rw[2] == pytest.approx(0.0)


def test_train_and_eval_active_zoom_smoke(tmp_path: Path):
    assert NUM_ZOOM_ACTIONS == 99
    tar_path, geocells_path, ckpt_path = _write_synthetic_shard_and_geocells(tmp_path, n_samples=4)

    args_f = parse_args([
        "--stage", "fusion-sft",
        "--checkpoint", str(ckpt_path),
        "--shards-dir", str(tar_path),
        "--val-tar", str(tar_path),
        "--geocells", str(geocells_path),
        "--out-dir", str(tmp_path / "out_f"),
        "--batch-size", "2",
        "--max-steps", "1",
        "--image-size", "224",
        "--device", "cpu",
    ])
    sum_f = train_active_zoom(args_f)
    assert sum_f["steps"] == 1
    assert (tmp_path / "out_f" / "best.pt").exists()

    args_g = parse_args([
        "--stage", "grpo",
        "--checkpoint", str(tmp_path / "out_f" / "best.pt"),
        "--shards-dir", str(tar_path),
        "--val-tar", str(tar_path),
        "--geocells", str(geocells_path),
        "--out-dir", str(tmp_path / "out_g"),
        "--batch-size", "2",
        "--group-size", "2",
        "--max-steps", "1",
        "--image-size", "224",
        "--device", "cpu",
    ])
    sum_g = train_active_zoom(args_g)
    assert sum_g["steps"] == 1
    assert (tmp_path / "out_g" / "best.pt").exists()

    table = load_geocell_table(geocells_path)
    az_model, _ = load_active_zoom_checkpoint(tmp_path / "out_g" / "best.pt", device="cpu", image_size=224)
    rep = evaluate_active_zoom_on_tar(az_model, [tar_path], table, batch_size=2, device="cpu", image_size=224)
    assert rep["count"] == 4
    assert set(rep["modes"].keys()) == {"overview", "random_crop", "salient_crop", "policy"}


def test_train_and_eval_active_zoom_v2_two_turn_croplora(tmp_path: Path):
    tar_path, geocells_path, ckpt_path = _write_synthetic_shard_and_geocells(tmp_path, n_samples=4)

    args_f = parse_args([
        "--stage", "fusion-sft",
        "--checkpoint", str(ckpt_path),
        "--shards-dir", str(tar_path),
        "--val-tar", str(tar_path),
        "--geocells", str(geocells_path),
        "--out-dir", str(tmp_path / "out_v2_f"),
        "--crop-lora-rank", "4",
        "--crop-lora-blocks", "2",
        "--num-zoom-turns", "2",
        "--batch-size", "2",
        "--max-steps", "1",
        "--image-size", "224",
        "--device", "cpu",
    ])
    sum_f = train_active_zoom(args_f)
    assert sum_f["steps"] == 1
    assert (tmp_path / "out_v2_f" / "best.pt").exists()

    args_g = parse_args([
        "--stage", "grpo",
        "--checkpoint", str(tmp_path / "out_v2_f" / "best.pt"),
        "--shards-dir", str(tar_path),
        "--val-tar", str(tar_path),
        "--geocells", str(geocells_path),
        "--out-dir", str(tmp_path / "out_v2_g"),
        "--num-zoom-turns", "2",
        "--batch-size", "2",
        "--group-size", "2",
        "--max-steps", "1",
        "--image-size", "224",
        "--device", "cpu",
    ])
    sum_g = train_active_zoom(args_g)
    assert sum_g["steps"] == 1

    table = load_geocell_table(geocells_path)
    az_model, _ = load_active_zoom_checkpoint(tmp_path / "out_v2_g" / "best.pt", device="cpu", image_size=224)
    assert az_model.az_config.num_zoom_turns == 2
    assert az_model.az_config.crop_lora_rank == 4
    rep = evaluate_active_zoom_on_tar(az_model, [tar_path], table, batch_size=2, device="cpu", image_size=224)
    assert rep["count"] == 4
    assert "policy_turn2_zoom_rate" in rep
