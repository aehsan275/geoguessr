import argparse
import json
from pathlib import Path
import time

import numpy as np

from common.geo import geoguessr_score, haversine_km
from data.dataset import make_torch_dataloader
from data.transforms import SIGLIP_IMAGE_SIZE
from instinct.geo_targets import GeocellTable, decode_predictions, load_geocell_table
from instinct.metrics import compute_geolocation_metrics
from instinct.model import InstinctConfig, build_instinct_model


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def blend_ensemble_probs(
    logits_a: np.ndarray,
    offsets_a: np.ndarray,
    logits_b: np.ndarray,
    offsets_b: np.ndarray,
    weight_b: float = 0.5,
    temp_a: float = 0.85,
    temp_b: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend calibrated geocell probabilities and offsets from two models."""
    la = np.asarray(logits_a, dtype=np.float64)
    lb = np.asarray(logits_b, dtype=np.float64)
    oa = np.asarray(offsets_a, dtype=np.float64)
    ob = np.asarray(offsets_b, dtype=np.float64)
    if la.shape != lb.shape or oa.shape != ob.shape or la.shape[0] != oa.shape[0]:
        raise ValueError(f"Incompatible shapes: logits {la.shape} vs {lb.shape}, offsets {oa.shape} vs {ob.shape}")
    wb = float(weight_b)
    if not (0.0 <= wb <= 1.0):
        raise ValueError(f"weight_b must be in [0, 1], got {weight_b}")
    wa = 1.0 - wb
    probs_a = _softmax_np(la, temperature=temp_a)
    probs_b = _softmax_np(lb, temperature=temp_b)
    return wa * probs_a + wb * probs_b, wa * oa + wb * ob


def _load_stage1_from_checkpoint(ckpt_path: Path, device: str):
    import torch

    from instinct.eval_active_zoom import load_active_zoom_checkpoint

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = InstinctConfig.from_dict(ckpt["config"])
    if "active_zoom_model" in ckpt:
        az_model, _ = load_active_zoom_checkpoint(ckpt_path, device=device)
        return az_model, cfg, True
    model = build_instinct_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, cfg, False


def collect_model_outputs(
    model,
    tar_paths: list[Path],
    image_size: int,
    batch_size: int = 32,
    num_workers: int = 2,
    device: str = "cuda",
    is_active_zoom: bool = False,
) -> dict:
    """Single forward pass over `tar_paths` returning logits, offsets, and ground-truth metadata."""
    import torch

    loader = make_torch_dataloader(
        tar_paths, batch_size=batch_size, train=False, size=int(image_size), num_workers=num_workers
    )
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    logits_list, off_list = [], []
    lats, lons, ctries, ids = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            imgs = batch["images"].to(device, non_blocking=(device == "cuda"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model.encode_overview(imgs) if is_active_zoom else model(imgs)
            logits_list.append(out["geocell_logits"].float().cpu().numpy())
            off_list.append(out["offsets"].float().cpu().numpy())
            lats.extend(float(x) for x in batch["lats"])
            lons.extend(float(x) for x in batch["lons"])
            ctries.extend(str(x) for x in batch["countries"])
            ids.extend(str(x) for x in batch["ids"])
    return {
        "logits": np.concatenate(logits_list, axis=0),
        "offsets": np.concatenate(off_list, axis=0),
        "lats": np.asarray(lats, dtype=np.float64),
        "lons": np.asarray(lons, dtype=np.float64),
        "countries": ctries,
        "ids": ids,
    }


def _score_probs(
    probs: np.ndarray,
    offsets: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    countries: list[str],
    ids: list[str],
    table: GeocellTable,
    decode_mode: str = "bayes",
    bayes_top_m: int = 128,
) -> dict:
    decoded = decode_predictions(probs, offsets, table, top_k=5, mode=decode_mode, bayes_top_m=bayes_top_m)
    for pred, t_lat, t_lon, sid in zip(decoded, lats, lons, ids):
        d_km = haversine_km(pred["pred_lat"], pred["pred_lon"], t_lat, t_lon)
        pred["id"] = sid
        pred["distance_km"] = round(d_km, 2)
        pred["score_5000"] = round(geoguessr_score(d_km), 2)
    return compute_geolocation_metrics(decoded, lats, lons, countries)


def evaluate_ensemble_on_tar(
    ckpt_a: Path,
    ckpt_b: Path,
    tar_paths: list[Path],
    table: GeocellTable,
    weights: tuple[float, ...] = (0.0, 0.40, 0.50, 0.60, 0.70, 1.0),
    temps: tuple[float, ...] = (0.70, 0.85, 1.0),
    batch_size: int = 32,
    num_workers: int = 2,
    device: str = "cuda",
) -> dict:
    """Run single pass per backbone and sweep ensemble weights & temperatures with Bayes decoding."""
    import torch

    t0 = time.perf_counter()
    model_a, cfg_a, is_az_a = _load_stage1_from_checkpoint(ckpt_a, device=device)
    out_a = collect_model_outputs(
        model_a, tar_paths, image_size=int(cfg_a.image_size or SIGLIP_IMAGE_SIZE),
        batch_size=batch_size, num_workers=num_workers, device=device, is_active_zoom=is_az_a,
    )
    del model_a
    if device == "cuda":
        torch.cuda.empty_cache()

    model_b, cfg_b, is_az_b = _load_stage1_from_checkpoint(ckpt_b, device=device)
    out_b = collect_model_outputs(
        model_b, tar_paths, image_size=int(cfg_b.image_size or SIGLIP_IMAGE_SIZE),
        batch_size=batch_size, num_workers=num_workers, device=device, is_active_zoom=is_az_b,
    )
    del model_b
    if device == "cuda":
        torch.cuda.empty_cache()

    if out_a["ids"] != out_b["ids"]:
        raise ValueError("Sample ordering mismatch between model A and model B")

    sweep: dict[str, dict] = {}
    best_key = ""
    best_score = -1.0
    for temp in temps:
        for wb in weights:
            probs, offs = blend_ensemble_probs(
                out_a["logits"], out_a["offsets"], out_b["logits"], out_b["offsets"],
                weight_b=wb, temp_a=temp, temp_b=temp,
            )
            m = _score_probs(
                probs, offs, out_a["lats"], out_a["lons"], out_a["countries"], out_a["ids"], table, decode_mode="bayes"
            )
            key = f"wb={wb:.2f}_T={temp:.2f}"
            sweep[key] = m
            print(
                f"[{key}] mean={m['mean_score_5000']} ({m['mean_score_25000']}/25k) "
                f"ctry={m['country_acc']} med={m['median_km']}km",
                flush=True,
            )
            if m["mean_score_5000"] > best_score:
                best_score = m["mean_score_5000"]
                best_key = key

    return {
        "ckpt_a": str(ckpt_a),
        "backbone_a": cfg_a.backbone_name,
        "image_size_a": cfg_a.image_size,
        "ckpt_b": str(ckpt_b),
        "backbone_b": cfg_b.backbone_name,
        "image_size_b": cfg_b.image_size,
        "count": len(out_a["ids"]),
        "best_key": best_key,
        "best_metrics": sweep[best_key],
        "sweep": sweep,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate 2-backbone probability ensemble with Bayes decoding.")
    p.add_argument("--ckpt-a", type=Path, required=True)
    p.add_argument("--ckpt-b", type=Path, required=True)
    p.add_argument("--tar", type=Path, required=True)
    p.add_argument("--geocells", type=Path, default=Path("data/splits/geocells_12k.parquet"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out-metrics", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    tar_paths = sorted(args.tar.glob("*.tar")) if args.tar.is_dir() else [args.tar]
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found at {args.tar}")
    table = load_geocell_table(args.geocells)
    report = evaluate_ensemble_on_tar(
        args.ckpt_a, args.ckpt_b, tar_paths, table,
        batch_size=args.batch_size, num_workers=args.num_workers, device=device,
    )
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_key": report["best_key"], **report["best_metrics"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
