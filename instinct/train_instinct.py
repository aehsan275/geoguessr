import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from data.dataset import make_torch_dataloader
from data.transforms import SIGLIP_IMAGE_SIZE
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from infra.gcs import AsyncGCSUploader, download_file as download_file_from_gcs, upload_file as sync_file_to_gcs
from instinct.active_zoom import expected_geoguessr_score_loss
from instinct.geo_targets import GeocellAssigner, build_haversine_soft_targets, load_geocell_table
from instinct.infer_candidates import evaluate_model_on_tar
from instinct.model import DEFAULT_BACKBONE, InstinctConfig, build_instinct_loss, build_instinct_model


def cosine_lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-6, float(step + 1) / float(warmup_steps))
    if step >= total_steps:
        return float(min_lr_ratio)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def estimate_total_steps(
    num_shards: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    max_steps: int = 0,
    approx_samples_per_shard: int = 10205,
) -> int:
    """Estimate optimizer steps across `epochs` without calling `len()` on IterableDataset."""
    if max_steps > 0:
        return int(max_steps)
    eff_batch = max(1, int(batch_size) * int(grad_accum))
    total_samples = max(1, int(num_shards)) * int(approx_samples_per_shard) * max(1, int(epochs))
    return max(1, math.ceil(total_samples / eff_batch))


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON record line to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 1 SigLIP-SO400M Instinct model on WebDataset shards.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--extra-shards-dir", type=Path, action="append", default=[])
    parser.add_argument("--shard-glob", default="train_*.tar")
    parser.add_argument("--val-tar", type=Path, default=None)
    parser.add_argument("--geocells", type=Path, default=Path("data/splits/geocells.parquet"))
    parser.add_argument("--reassign-geocells", action="store_true")
    parser.add_argument("--init-backbone-from", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/instinct_1m"))
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--image-size", type=int, default=SIGLIP_IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--shuffle-buffer", type=int, default=2048)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--freeze-backbone-steps", type=int, default=200)
    parser.add_argument("--smooth-tau-km", type=float, default=75.0)
    parser.add_argument("--smooth-top-k", type=int, default=64)
    parser.add_argument("--country-loss-weight", type=float, default=0.25)
    parser.add_argument("--offset-loss-weight", type=float, default=0.5)
    parser.add_argument("--geo-loss-weight", type=float, default=0.0)
    parser.add_argument("--hard-mining-alpha", type=float, default=0.0)
    parser.add_argument("--eval-every-steps", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=0)
    parser.add_argument("--max-wall-minutes", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--run-cap-cad", type=float, default=25.0)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    parser.add_argument("--budget-check-steps", type=int, default=25)
    return parser.parse_args(argv)


def load_backbone_warmstart(model, ckpt_path: Path) -> int:
    """Load matching-shape weights (backbone, head_norm, offset_head, country_head) from a prior checkpoint."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = ckpt.get("model", ckpt)
    dst_state = model.state_dict()
    loaded = 0
    filtered = {}
    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            filtered[k] = v
            loaded += 1
    model.load_state_dict(filtered, strict=False)
    return loaded


def train(args: argparse.Namespace) -> dict:
    """Run Spot-resumable Stage 1 Instinct training with hard budget abort."""
    import torch

    from common.geo import latlon_to_xyz

    watchdog = BudgetWatchdog(
        hourly_usd=args.hourly_usd,
        prior_spend_cad=args.prior_spend_cad,
        hard_cap_cad=args.hard_cap_cad,
        run_cap_cad=args.run_cap_cad,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"
    summary_path = args.out_dir / "train_summary.json"

    shard_dirs = [args.shards_dir, *list(args.extra_shards_dir)]
    glob_pats = [g.strip() for g in str(args.shard_glob).split(",") if g.strip()]
    train_shards = []
    for sdir in shard_dirs:
        for pat in glob_pats:
            train_shards.extend(sdir.glob(pat))
    train_shards = sorted(set(train_shards))
    if not train_shards:
        raise FileNotFoundError(f"No {args.shard_glob} shards found in {shard_dirs}")
    if args.val_tar is not None:
        val_paths = sorted(args.val_tar.glob("*.tar")) if args.val_tar.is_dir() else [args.val_tar]
    else:
        val_shard = args.shards_dir / "val_200.tar"
        val_paths = [val_shard] if val_shard.exists() else []

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    table = load_geocell_table(args.geocells)
    assigner = GeocellAssigner(table) if args.reassign_geocells else None
    cx, cy, cz = latlon_to_xyz(table.centroid_lats, table.centroid_lons)
    cell_xyz = torch.tensor(np.column_stack([cx, cy, cz]), dtype=torch.float32, device=device)

    neighbor_ids, neighbor_probs = build_haversine_soft_targets(
        table, tau_km=args.smooth_tau_km, top_k=args.smooth_top_k
    )
    cfg = InstinctConfig(
        backbone_name=args.backbone,
        image_size=int(args.image_size),
        num_geocells=table.num_geocells,
        num_countries=table.num_countries,
        smooth_tau_km=args.smooth_tau_km,
        smooth_top_k=args.smooth_top_k,
        country_loss_weight=args.country_loss_weight,
        offset_loss_weight=args.offset_loss_weight,
        grad_checkpointing=not args.no_grad_checkpointing,
    )
    model = build_instinct_model(cfg, pretrained=True).to(device)
    if args.init_backbone_from is not None and not args.resume:
        loaded_tensors = load_backbone_warmstart(model, args.init_backbone_from)
        print(f"Warm-started {loaded_tensors} tensors from {args.init_backbone_from}", flush=True)
    criterion = build_instinct_loss(cfg, neighbor_ids, neighbor_probs, table.geocell_to_country_idx).to(device)

    total_steps = (
        args.total_steps
        if args.total_steps > 0
        else estimate_total_steps(len(train_shards), args.epochs, args.batch_size, args.grad_accum, args.max_steps)
    )
    param_groups = model.parameter_groups(args.backbone_lr, args.head_lr, args.weight_decay)
    try:
        optimizer = torch.optim.AdamW(param_groups, fused=(device == "cuda"))
    except TypeError:
        optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: cosine_lr_multiplier(s, args.warmup_steps, total_steps)
    )

    start_epoch = 0
    global_step = 0
    resume_count = 0
    best_val_score = -1.0
    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"

    if args.resume:
        if not log_path.exists():
            download_file_from_gcs(args.gcs_out, "train_log.jsonl", log_path)
        if not latest_path.exists():
            download_file_from_gcs(args.gcs_out, "latest.pt", latest_path)
        if latest_path.exists():
            ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("global_step", 0))
            resume_count = int(ckpt.get("resume_count", 0)) + 1
            best_val_score = float(ckpt.get("best_val_score", -1.0))

    model.set_backbone_trainable(global_step >= args.freeze_backbone_steps)
    loader = make_torch_dataloader(
        train_shards,
        batch_size=args.batch_size,
        train=True,
        size=int(args.image_size),
        shuffle_buffer=args.shuffle_buffer,
        num_workers=args.num_workers,
        seed=args.seed,
        drop_last=True,
    )

    def _save_ckpt(path: Path, epoch_idx: int, include_optimizer: bool = True) -> None:
        payload = {
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "epoch": epoch_idx,
            "global_step": global_step,
            "resume_count": resume_count,
            "best_val_score": best_val_score,
        }
        if include_optimizer:
            payload["optimizer"] = optimizer.state_dict()
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)

    eval_upload_s = 0.0
    uploader = AsyncGCSUploader()

    def _run_eval(epoch_idx: int) -> dict | None:
        nonlocal best_val_score, eval_upload_s
        if not val_paths:
            return None
        ev_t0 = time.perf_counter()
        metrics, _ = evaluate_model_on_tar(
            model,
            val_paths,
            table,
            batch_size=args.batch_size,
            num_workers=min(2, args.num_workers),
            device=device,
            decode_mode="bayes",
            temperature=0.85,
            image_size=int(args.image_size),
        )
        append_jsonl(log_path, {"event": "val", "epoch": epoch_idx, "step": global_step, **metrics})
        uploader.wait_all()
        _save_ckpt(latest_path, epoch_idx, include_optimizer=True)
        uploader.submit(latest_path, args.gcs_out)
        if metrics["mean_score_5000"] > best_val_score:
            best_val_score = metrics["mean_score_5000"]
            _save_ckpt(best_path, epoch_idx, include_optimizer=False)
            uploader.submit(best_path, args.gcs_out)
        uploader.submit(log_path, args.gcs_out)
        eval_upload_s += time.perf_counter() - ev_t0
        return metrics

    train_t0 = time.perf_counter()
    images_seen = 0
    first_loss: float | None = None
    last_loss: float | None = None
    last_val_metrics: dict | None = None
    aborted_for_budget = False
    current_epoch = start_epoch

    def _on_abort() -> None:
        uploader.wait_all()
        _save_ckpt(latest_path, current_epoch, include_optimizer=True)
        append_jsonl(log_path, {"event": "budget_abort", "epoch": current_epoch, "step": global_step})
        sync_file_to_gcs(latest_path, args.gcs_out)
        sync_file_to_gcs(log_path, args.gcs_out)

    try:
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, args.epochs):
            current_epoch = epoch
            if hasattr(loader.dataset, "epoch"):
                loader.dataset.epoch = epoch * 1000 + resume_count
            model.train()
            micro_step = 0
            wall_stopped = False

            for batch in loader:
                if global_step == args.freeze_backbone_steps:
                    model.set_backbone_trainable(True)

                imgs = batch["images"].to(device, non_blocking=(device == "cuda"))
                if assigner is not None:
                    new_gids, new_dlat, new_dlon = assigner.assign_batch(
                        batch["lats"], batch["lons"], batch["countries"]
                    )
                    gids = torch.from_numpy(new_gids).to(device, non_blocking=(device == "cuda"))
                    target_offsets = torch.from_numpy(np.column_stack([new_dlat, new_dlon])).to(
                        device, non_blocking=(device == "cuda")
                    )
                else:
                    gids = batch["geocell_ids"].to(device, non_blocking=(device == "cuda"))
                    target_offsets = torch.stack([batch["dlat"], batch["dlon"]], dim=-1).to(
                        device, non_blocking=(device == "cuda")
                    )
                gt_lats = torch.as_tensor(batch["lats"], dtype=torch.float32, device=device)
                gt_lons = torch.as_tensor(batch["lons"], dtype=torch.float32, device=device)
                images_seen += int(imgs.shape[0])

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(imgs)
                    geo_l_vec = None
                    sample_weights = None
                    if args.geo_loss_weight > 0.0 or args.hard_mining_alpha > 0.0:
                        geo_l_vec = expected_geoguessr_score_loss(
                            outputs["geocell_logits"], gt_lats, gt_lons, cell_xyz, return_per_sample=True
                        )
                    if args.hard_mining_alpha > 0.0 and geo_l_vec is not None:
                        sample_weights = 1.0 + float(args.hard_mining_alpha) * geo_l_vec.detach()

                    loss, stats = criterion(outputs, gids, target_offsets, sample_weights=sample_weights)
                    if args.geo_loss_weight > 0.0 and geo_l_vec is not None:
                        if sample_weights is not None:
                            norm_w = sample_weights / sample_weights.mean().clamp_min(1e-6)
                            geo_l = (norm_w * geo_l_vec).mean()
                        else:
                            geo_l = geo_l_vec.mean()
                        loss = loss + float(args.geo_loss_weight) * geo_l
                        stats["geo_score_loss"] = float(geo_l.detach())
                        stats["loss"] = float(loss.detach())

                (loss / float(args.grad_accum)).backward()
                micro_step += 1
                if first_loss is None:
                    first_loss = stats["loss"]
                last_loss = stats["loss"]

                if micro_step % args.grad_accum != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == 1:
                    append_jsonl(log_path, {"event": "train", "epoch": epoch, "step": global_step, **stats})
                if global_step % 50 == 0 or global_step == 1:
                    pure_s = max(1e-6, (time.perf_counter() - train_t0) - eval_upload_s)
                    vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
                    print(
                        f"step={global_step}/{total_steps} loss={stats['loss']:.4f} "
                        f"geo={stats['geocell_loss']:.4f} ctry={stats['country_loss']:.4f} "
                        f"imgs/s={images_seen / pure_s:.1f} vram_gb={vram:.2f}",
                        flush=True,
                    )

                if args.budget_check_steps > 0 and global_step % args.budget_check_steps == 0:
                    watchdog.check_or_abort(on_abort=_on_abort)

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                    last_val_metrics = _run_eval(epoch)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
                if args.max_wall_minutes > 0 and (time.perf_counter() - train_t0) >= args.max_wall_minutes * 60.0:
                    wall_stopped = True
                    break

            if wall_stopped:
                last_val_metrics = _run_eval(epoch)
                if last_val_metrics is None:
                    _save_ckpt(latest_path, epoch, include_optimizer=True)
                    sync_file_to_gcs(latest_path, args.gcs_out)
                break

            if args.max_steps > 0 and global_step >= args.max_steps:
                if last_val_metrics is None or (args.eval_every_steps > 0 and global_step % args.eval_every_steps != 0):
                    last_val_metrics = _run_eval(epoch)
                break

            last_val_metrics = _run_eval(epoch + 1)

    except BudgetExceededError as exc:
        aborted_for_budget = True
        print(f"ABORTED TRAINING: {exc}")
    finally:
        uploader.close()

    elapsed = max(1e-6, (time.perf_counter() - train_t0) - eval_upload_s)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device == "cuda" else 0.0
    summary = {
        "device": device,
        "bf16": use_bf16,
        "global_step": global_step,
        "images_seen": images_seen,
        "elapsed_s": round(elapsed, 2),
        "imgs_per_sec": round(images_seen / elapsed, 2),
        "peak_vram_gb": peak_vram_gb,
        "first_loss": round(first_loss, 4) if first_loss is not None else None,
        "last_loss": round(last_loss, 4) if last_loss is not None else None,
        "best_val_score_5000": round(best_val_score, 2) if best_val_score >= 0 else None,
        "last_val_metrics": last_val_metrics,
        "est_run_cad": round(watchdog.run_spend_cad(), 4),
        "aborted_for_budget": aborted_for_budget,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sync_file_to_gcs(summary_path, args.gcs_out)
    sync_file_to_gcs(log_path, args.gcs_out)
    if aborted_for_budget:
        raise SystemExit(42)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = train(args)
    print(f"Training complete: {summary}")


if __name__ == "__main__":
    main()
