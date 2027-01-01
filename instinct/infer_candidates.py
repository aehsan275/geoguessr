import argparse
import json
from pathlib import Path

import numpy as np

from common.geo import geoguessr_score, haversine_km
from data.dataset import make_torch_dataloader
from data.transforms import SIGLIP_IMAGE_SIZE
from instinct.geo_targets import GeocellTable, decode_predictions, load_geocell_table
from instinct.metrics import compute_geolocation_metrics
from instinct.model import InstinctConfig, build_instinct_model


def write_candidates_jsonl(records: list[dict], out_path: Path) -> None:
    """Write per-sample top-5 candidate predictions to JSONL atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    tmp.replace(out_path)


def evaluate_model_on_tar(
    model,
    tar_paths: list[Path],
    table: GeocellTable,
    batch_size: int = 64,
    num_workers: int = 4,
    device: str = "cuda",
    top_k: int = 5,
    decode_mode: str = "argmax",
    temperature: float = 1.0,
    image_size: int | None = None,
) -> tuple[dict, list[dict]]:
    """Run inference on packed `.tar` shards and return `(metrics, candidate_records)`."""
    import torch

    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    eff_size = int(image_size) if (image_size is not None and image_size > 0) else int(
        getattr(getattr(model, "config", None), "image_size", SIGLIP_IMAGE_SIZE)
    )
    loader = make_torch_dataloader(
        tar_paths, batch_size=batch_size, train=False, size=eff_size, num_workers=num_workers
    )
    was_training = model.training
    model.eval()
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    all_preds: list[dict] = []
    true_lats: list[float] = []
    true_lons: list[float] = []
    true_countries: list[str] = []

    with torch.inference_mode():
        for batch in loader:
            imgs = batch["images"].to(device, non_blocking=(device == "cuda"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(imgs)
            logits_f = outputs["geocell_logits"].float()
            if temperature != 1.0:
                logits_f = logits_f / float(temperature)
            probs = torch.softmax(logits_f, dim=-1).cpu().numpy()
            offsets = outputs["offsets"].float().cpu().numpy()
            decoded = decode_predictions(probs, offsets, table, top_k=top_k, mode=decode_mode)

            for i, pred in enumerate(decoded):
                t_lat = float(batch["lats"][i])
                t_lon = float(batch["lons"][i])
                t_country = str(batch["countries"][i])
                dist_km = haversine_km(pred["pred_lat"], pred["pred_lon"], t_lat, t_lon)
                pred["id"] = str(batch["ids"][i])
                pred["true_lat"] = round(t_lat, 5)
                pred["true_lon"] = round(t_lon, 5)
                pred["true_country_iso2"] = t_country
                pred["distance_km"] = round(dist_km, 2)
                pred["score_5000"] = round(geoguessr_score(dist_km), 2)
                all_preds.append(pred)
                true_lats.append(t_lat)
                true_lons.append(t_lon)
                true_countries.append(t_country)

    if was_training:
        model.train()

    metrics = compute_geolocation_metrics(
        all_preds,
        np.array(true_lats, dtype=np.float64),
        np.array(true_lons, dtype=np.float64),
        true_countries,
    )
    return metrics, all_preds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Stage 1 Instinct checkpoint and export top-5 candidates.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tar", type=Path, required=True, help="Path to a .tar shard or directory of .tar shards.")
    parser.add_argument("--geocells", type=Path, default=Path("data/splits/geocells.parquet"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=0, help="0 = auto from checkpoint config")
    parser.add_argument("--decode-mode", choices=("argmax", "bayes"), default="argmax")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--out-candidates", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    target_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    tar_paths = sorted(args.tar.glob("*.tar")) if args.tar.is_dir() else [args.tar]
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found at {args.tar}")

    table = load_geocell_table(args.geocells)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = InstinctConfig.from_dict(ckpt["config"])
    model = build_instinct_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(target_device)

    metrics, records = evaluate_model_on_tar(
        model,
        tar_paths,
        table,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=target_device,
        decode_mode=args.decode_mode,
        temperature=args.temperature,
        image_size=args.image_size if args.image_size > 0 else None,
    )
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.out_candidates is not None:
        write_candidates_jsonl(records, args.out_candidates)
    print(f"Eval metrics: {metrics}")


if __name__ == "__main__":
    main()
