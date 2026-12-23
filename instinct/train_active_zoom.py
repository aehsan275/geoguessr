import argparse
import json
from pathlib import Path
import time

import numpy as np

from common.geo import geoguessr_score, haversine_km, latlon_to_xyz
from data.dataset import iter_tar_samples
from data.transforms import SIGLIP_IMAGE_SIZE, transform_image
from detective.zoom_env import crop_native_resolution, find_salient_zoom_box
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from infra.gcs import upload_file
from instinct.active_zoom import (
    NUM_ZOOM_ACTIONS,
    ZOOM_ACTION_GRID,
    ActiveZoomConfig,
    action_to_box_coords,
    expected_geoguessr_score_loss,
)
from instinct.eval_active_zoom import evaluate_active_zoom_on_tar, load_active_zoom_checkpoint
from instinct.geo_targets import (
    OFFSET_DLAT_CLIP,
    OFFSET_DLON_CLIP,
    GeocellTable,
    build_haversine_soft_targets,
    decode_predictions,
    load_geocell_table,
)
from instinct.train_instinct import append_jsonl, cosine_lr_multiplier


def _resolve_tar_paths(shards_dir: Path, glob_pat: str = "*.tar") -> list[Path]:
    if shards_dir.is_file():
        return [shards_dir]
    paths = sorted(shards_dir.glob(glob_pat))
    if not paths:
        raise FileNotFoundError(f"No shards matching {glob_pat} in {shards_dir}")
    return paths


def _build_cell_xyz_tensor(table: GeocellTable, device: str):
    import torch

    x, y, z = latlon_to_xyz(table.centroid_lats, table.centroid_lons)
    return torch.tensor(np.column_stack([x, y, z]), dtype=torch.float32, device=device)


def _compute_supervised_loss(
    outputs: dict,
    gt_lats,
    gt_lons,
    cell_xyz,
    targets_t,
    nbr_ids_t,
    nbr_probs_t,
    country_t,
    offset_t,
    *,
    soft_w: float,
    geo_w: float,
    country_w: float = 0.25,
    offset_w: float = 0.5,
    offset_beta: float = 0.25,
):
    import torch
    import torch.nn.functional as F

    g_logits = outputs["geocell_logits"].float()
    log_probs = F.log_softmax(g_logits, dim=-1)
    idx = nbr_ids_t[targets_t]
    weights = nbr_probs_t[targets_t]
    soft_ce = -(weights * torch.gather(log_probs, 1, idx)).sum(dim=1).mean()
    geo_loss = expected_geoguessr_score_loss(g_logits, gt_lats, gt_lons, cell_xyz)
    c_ce = F.cross_entropy(outputs["country_logits"].float(), country_t)
    o_loss = F.smooth_l1_loss(outputs["offsets"].float(), offset_t, beta=offset_beta)
    return soft_w * soft_ce + geo_w * geo_loss + country_w * c_ce + offset_w * o_loss


def compute_grpo_zoom_rewards(
    zoom_scores: list[float],
    overview_scores: list[float],
    used_zoom: list[bool],
    zoom_cost: float = 0.01,
) -> list[float]:
    """Compute exact GeoGuessr score-delta rewards with a zoom compute threshold."""
    rewards = []
    for s_z, s_ov, z in zip(zoom_scores, overview_scores, used_zoom):
        r = (float(s_z) - float(s_ov)) / 500.0 - (zoom_cost if z else 0.0)
        rewards.append(r)
    return rewards


def _assign_batch_targets(metas: list[dict], table: GeocellTable, device: str):
    import torch

    lats = np.array([float(m["latitude"]) for m in metas], dtype=np.float64)
    lons = np.array([float(m["longitude"]) for m in metas], dtype=np.float64)
    cell_xyz_np = np.column_stack(latlon_to_xyz(table.centroid_lats, table.centroid_lons))
    gt_xyz_np = np.column_stack(latlon_to_xyz(lats, lons))
    cell_ids = np.argmax(gt_xyz_np @ cell_xyz_np.T, axis=1).astype(np.int64)
    c_ids = table.geocell_to_country_idx[cell_ids]
    dlat = np.clip(lats - table.centroid_lats[cell_ids], -OFFSET_DLAT_CLIP, OFFSET_DLAT_CLIP)
    dlon = np.clip(((lons - table.centroid_lons[cell_ids] + 180.0) % 360.0) - 180.0, -OFFSET_DLON_CLIP, OFFSET_DLON_CLIP)
    offsets = np.column_stack([dlat, dlon])
    return (
        torch.tensor(lats, dtype=torch.float32, device=device),
        torch.tensor(lons, dtype=torch.float32, device=device),
        torch.tensor(cell_ids, dtype=torch.long, device=device),
        torch.tensor(c_ids, dtype=torch.long, device=device),
        torch.tensor(offsets, dtype=torch.float32, device=device),
    )


def _save_az_checkpoint(path: Path, az_model, ckpt_base: dict, metrics: dict | None = None) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": ckpt_base["config"],
        "az_config": az_model.az_config.to_dict(),
        "model": az_model.instinct.state_dict(),
        "active_zoom_model": az_model.state_dict(),
        "metrics": metrics,
    }
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _configure_trainable_params(az_model, stage: str, lr: float, unfreeze_top_blocks: int = 2):
    import torch

    for p in az_model.parameters():
        p.requires_grad = False

    if stage == "metric-sft":
        for name, p in az_model.instinct.named_parameters():
            if not name.startswith("backbone."):
                p.requires_grad = True
        blocks = getattr(az_model.instinct.backbone, "blocks", None)
        if blocks is not None and unfreeze_top_blocks > 0:
            for blk in blocks[-unfreeze_top_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
        for attr in ("norm", "attn_pool"):
            mod = getattr(az_model.instinct.backbone, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
    elif stage == "fusion-sft":
        fusion_params = []
        for p in az_model.fusion_mlp.parameters():
            p.requires_grad = True
            fusion_params.append(p)
        lora_params = az_model.crop_lora_parameters()
        for p in lora_params:
            p.requires_grad = True
        groups = [{"params": fusion_params, "lr": lr, "weight_decay": 1e-2}]
        if lora_params:
            groups.append({"params": lora_params, "lr": lr * 0.5, "weight_decay": 1e-4})
        return torch.optim.AdamW(groups)
    elif stage == "grpo":
        policy_params = []
        for mod in (az_model.policy_proj, az_model.policy_spatial_head, az_model.no_zoom_head):
            for p in mod.parameters():
                p.requires_grad = True
                policy_params.append(p)
        fusion_params = []
        for p in az_model.fusion_mlp.parameters():
            p.requires_grad = True
            fusion_params.append(p)
        groups = [
            {"params": policy_params, "lr": lr, "weight_decay": 1e-4},
            {"params": fusion_params, "lr": lr * 0.1, "weight_decay": 1e-2},
        ]
        return torch.optim.AdamW(groups)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    params = [p for p in az_model.parameters() if p.requires_grad]
    use_fused = any(p.is_cuda for p in params)
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, fused=use_fused)
    except TypeError:
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)


def _encode_deduped_crops(az_model, batch_imgs, items: list[tuple[int, int, int]], image_size: int, device: str, use_bf16: bool):
    """Deduplicate `(bi, aid)` crop pairs before ViT encoding, then scatter back to `items` order."""
    import torch

    unique_keys: dict[tuple[int, int], int] = {}
    unique_imgs = []
    scatter_idx = []
    for bi, _gi, aid in items:
        key = (bi, aid)
        uidx = unique_keys.get(key)
        if uidx is None:
            uidx = len(unique_imgs)
            unique_keys[key] = uidx
            unique_imgs.append(transform_image(crop_native_resolution(batch_imgs[bi], ZOOM_ACTION_GRID[aid]), train=False, size=image_size))
        scatter_idx.append(uidx)

    zcrop_t = torch.from_numpy(np.stack(unique_imgs, axis=0)).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        zh_unique = az_model.encode_crop(zcrop_t)
    idx_t = torch.tensor(scatter_idx, dtype=torch.long, device=device)
    return zh_unique[idx_t]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 2C Active-Zoom Instinct (metric-sft, fusion-sft, grpo).")
    parser.add_argument("--stage", choices=("metric-sft", "fusion-sft", "grpo"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--shard-glob", default="*.tar")
    parser.add_argument("--val-tar", type=Path, default=None)
    parser.add_argument("--geocells", type=Path, default=Path("data/splits/geocells.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/active_zoom_1m"))
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-wall-minutes", type=int, default=0)
    parser.add_argument("--crop-lora-rank", type=int, default=0)
    parser.add_argument("--crop-lora-blocks", type=int, default=0)
    parser.add_argument("--num-zoom-turns", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--zoom-cost", type=float, default=0.0)
    parser.add_argument("--entropy-coef", type=float, default=0.03)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--hard-conf-threshold", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--val-max-samples", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=SIGLIP_IMAGE_SIZE)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=10.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    return parser.parse_args(argv)


def train_active_zoom(args: argparse.Namespace) -> dict:
    import torch
    import torch.nn.functional as F

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    watchdog = BudgetWatchdog(
        hourly_usd=args.hourly_usd,
        prior_spend_cad=args.prior_spend_cad,
        hard_cap_cad=args.hard_cap_cad,
        run_cap_cad=args.run_cap_cad,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"{args.stage}_log.jsonl"
    best_path = args.out_dir / "best.pt"

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    table = load_geocell_table(args.geocells)
    nbr_ids_np, nbr_probs_np = build_haversine_soft_targets(table, tau_km=75.0, top_k=64)
    nbr_ids_t = torch.tensor(nbr_ids_np, dtype=torch.long, device=device)
    nbr_probs_t = torch.tensor(nbr_probs_np, dtype=torch.float32, device=device)
    cell_xyz = _build_cell_xyz_tensor(table, device=device)

    az_cfg_req = ActiveZoomConfig(
        crop_lora_rank=args.crop_lora_rank,
        crop_lora_blocks=args.crop_lora_blocks,
        num_zoom_turns=args.num_zoom_turns,
    )
    az_model, ckpt_base = load_active_zoom_checkpoint(
        args.checkpoint, device=device, image_size=args.image_size, az_config=az_cfg_req
    )
    if hasattr(az_model.instinct.backbone, "set_grad_checkpointing"):
        az_model.instinct.backbone.set_grad_checkpointing(False)
    if args.num_zoom_turns > 1 and az_model.az_config.num_zoom_turns != args.num_zoom_turns:
        az_model.az_config.num_zoom_turns = args.num_zoom_turns
    has_crop_lora = len(az_model.crop_lora_parameters()) > 0
    num_turns = max(1, int(az_model.az_config.num_zoom_turns))
    optimizer = _configure_trainable_params(az_model, args.stage, lr=args.lr)
    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    tar_paths = _resolve_tar_paths(args.shards_dir, args.shard_glob)
    val_paths = _resolve_tar_paths(args.val_tar) if args.val_tar is not None else None

    total_steps_est = max(1, args.max_steps if args.max_steps > 0 else 2000 * max(1, args.epochs))
    warmup_steps = max(1, int(0.05 * total_steps_est))
    best_val_score = -1.0
    step = 0
    aborted = False
    t0 = time.perf_counter()

    def _run_val() -> float | None:
        nonlocal best_val_score
        if val_paths is None:
            return None
        val_modes = ("overview",) if args.stage == "metric-sft" else ("overview", "salient_crop", "policy")
        rep = evaluate_active_zoom_on_tar(
            az_model,
            val_paths,
            table,
            modes=val_modes,
            batch_size=max(16, args.batch_size),
            device=device,
            seed=args.seed,
            max_samples=args.val_max_samples,
            image_size=args.image_size,
        )
        key = "overview" if args.stage == "metric-sft" else ("salient_crop" if args.stage == "fusion-sft" else "policy")
        score = float(rep["modes"][key]["mean_score_5000"])
        append_jsonl(log_path, {"event": "val", "step": step, "report": rep})
        print(f"[{args.stage}] val step={step} {key}={score:.2f}", flush=True)
        if score > best_val_score:
            best_val_score = score
            _save_az_checkpoint(best_path, az_model, ckpt_base, metrics=rep)
            upload_file(best_path, args.gcs_out)
        return score

    try:
        for epoch in range(args.epochs):
            batch_imgs, batch_metas = [], []
            for img, meta in iter_tar_samples(tar_paths, shuffle_shards=True, shuffle_buffer=256, seed=args.seed + epoch):
                batch_imgs.append(img)
                batch_metas.append(meta)
                if len(batch_imgs) < max(1, args.batch_size):
                    continue

                gt_lats, gt_lons, targets_t, country_t, offset_t = _assign_batch_targets(batch_metas, table, device)
                use_train_aug = args.stage == "metric-sft"
                ov_arr = np.stack([transform_image(im, train=use_train_aug, size=args.image_size, rng=rng) for im in batch_imgs], axis=0)
                ov_t = torch.from_numpy(ov_arr).to(device)
                az_model.train()
                if not use_train_aug:
                    az_model.instinct.eval()

                if args.stage == "metric-sft":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = az_model.encode_overview(ov_t)
                        loss = _compute_supervised_loss(
                            out, gt_lats, gt_lons, cell_xyz, targets_t, nbr_ids_t, nbr_probs_t, country_t, offset_t,
                            soft_w=0.3, geo_w=0.7,
                        )
                    (loss / max(1, args.grad_accum)).backward()
                    loss_val = float(loss.detach())
                    extra = {}
                elif args.stage == "fusion-sft":
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        ov_out = az_model.encode_overview(ov_t)
                    crops1, coords1, z_masks1 = [], [], []
                    crops2, coords2, z_masks2 = [], [], []
                    for im in batch_imgs:
                        p = float(rng.random())
                        if p < 0.15:
                            crops1.append(ov_arr[0])
                            coords1.append(action_to_box_coords(0))
                            z_masks1.append(0.0)
                            if num_turns >= 2:
                                crops2.append(ov_arr[0])
                                coords2.append(action_to_box_coords(0))
                                z_masks2.append(0.0)
                        elif p < 0.65:
                            box = find_salient_zoom_box(im)
                            crops1.append(transform_image(crop_native_resolution(im, box), train=False, size=args.image_size))
                            coords1.append((box.x1 / 1000.0, box.y1 / 1000.0, box.x2 / 1000.0, box.y2 / 1000.0))
                            z_masks1.append(1.0)
                            if num_turns >= 2:
                                if float(rng.random()) < 0.5:
                                    aid2 = int(rng.integers(1, NUM_ZOOM_ACTIONS))
                                    box2 = ZOOM_ACTION_GRID[aid2]
                                    crops2.append(transform_image(crop_native_resolution(im, box2), train=False, size=args.image_size))
                                    coords2.append(action_to_box_coords(aid2))
                                    z_masks2.append(1.0)
                                else:
                                    crops2.append(ov_arr[0])
                                    coords2.append(action_to_box_coords(0))
                                    z_masks2.append(0.0)
                        else:
                            aid = int(rng.integers(1, NUM_ZOOM_ACTIONS))
                            box = ZOOM_ACTION_GRID[aid]
                            crops1.append(transform_image(crop_native_resolution(im, box), train=False, size=args.image_size))
                            coords1.append(action_to_box_coords(aid))
                            z_masks1.append(1.0)
                            if num_turns >= 2:
                                aid2 = int(rng.integers(1, NUM_ZOOM_ACTIONS))
                                box2 = ZOOM_ACTION_GRID[aid2]
                                crops2.append(transform_image(crop_native_resolution(im, box2), train=False, size=args.image_size))
                                coords2.append(action_to_box_coords(aid2))
                                z_masks2.append(1.0)

                    crop_t = torch.from_numpy(np.stack(crops1, axis=0)).to(device)
                    coords_t = torch.tensor(coords1, dtype=torch.float32, device=device)
                    mask_t = torch.tensor(z_masks1, dtype=torch.float32, device=device)
                    with torch.set_grad_enabled(has_crop_lora), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        h_crop = az_model.encode_crop(crop_t)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        fused = az_model.fuse_from_features(ov_out["h_ov"].detach(), h_crop, coords_t, mask_t)
                        if num_turns >= 2:
                            crop2_t = torch.from_numpy(np.stack(crops2, axis=0)).to(device)
                            coords2_t = torch.tensor(coords2, dtype=torch.float32, device=device)
                            mask2_t = torch.tensor(z_masks2, dtype=torch.float32, device=device)
                            with torch.set_grad_enabled(has_crop_lora):
                                h_crop2 = az_model.encode_crop(crop2_t)
                            fused = az_model.fuse_from_features(fused["h_fused"], h_crop2, coords2_t, mask2_t)
                        loss = _compute_supervised_loss(
                            fused, gt_lats, gt_lons, cell_xyz, targets_t, nbr_ids_t, nbr_probs_t, country_t, offset_t,
                            soft_w=0.4, geo_w=0.6,
                        )
                    (loss / max(1, args.grad_accum)).backward()
                    loss_val = float(loss.detach())
                    extra = {}
                else:
                    # GRPO Active-Zoom RL
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        ov_out = az_model.encode_overview(ov_t)
                    p_logits = az_model.policy_logits(ov_out["patch_tokens"].detach(), ov_out["geocell_logits"].detach())
                    dist = torch.distributions.Categorical(logits=p_logits.float())
                    g_actions = dist.sample((args.group_size,)).transpose(0, 1)  # [B, G]
                    old_log_probs = dist.log_prob(g_actions.transpose(0, 1)).transpose(0, 1).detach()

                    ov_probs = torch.softmax(ov_out["geocell_logits"].float(), dim=-1).cpu().numpy()
                    ov_offsets = ov_out["offsets"].float().cpu().numpy()
                    ov_top_prob = ov_probs.max(axis=1)
                    hard_thresh = float(getattr(args, "hard_conf_threshold", 0.0))
                    confident_mask = (hard_thresh > 0.0) & (ov_top_prob >= hard_thresh)
                    ov_dec = decode_predictions(ov_probs, ov_offsets, table, top_k=1)
                    ov_scores = [
                        float(geoguessr_score(haversine_km(d["pred_lat"], d["pred_lon"], float(m["latitude"]), float(m["longitude"]))))
                        for d, m in zip(ov_dec, batch_metas)
                    ]

                    flat_zoom_items: list[tuple[int, int, int]] = []
                    for bi in range(len(batch_imgs)):
                        if bool(confident_mask[bi]):
                            continue
                        for gi in range(args.group_size):
                            aid = int(g_actions[bi, gi].item())
                            if aid != 0:
                                flat_zoom_items.append((bi, gi, aid))

                    rollout_scores = [[ov_scores[bi] for _ in range(args.group_size)] for bi in range(len(batch_imgs))]
                    best_zoom_per_img = {}
                    state1_h = ov_out["h_ov"].detach().unsqueeze(1).expand(-1, args.group_size, -1).clone()
                    state1_logits = ov_out["geocell_logits"].detach().unsqueeze(1).expand(-1, args.group_size, -1).clone()
                    if flat_zoom_items:
                        zcoord_t = torch.tensor([action_to_box_coords(x[2]) for x in flat_zoom_items], dtype=torch.float32, device=device)
                        zmask_t = torch.ones(len(flat_zoom_items), dtype=torch.float32, device=device)
                        zh_ov = ov_out["h_ov"][[x[0] for x in flat_zoom_items]].detach()
                        zh_crop = _encode_deduped_crops(az_model, batch_imgs, flat_zoom_items, args.image_size, device, use_bf16)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            zfused = az_model.fuse_from_features(zh_ov, zh_crop, zcoord_t, zmask_t)
                        zprobs = torch.softmax(zfused["geocell_logits"].float(), dim=-1).cpu().numpy()
                        zoffs = zfused["offsets"].float().cpu().numpy()
                        zdec = decode_predictions(zprobs, zoffs, table, top_k=1)
                        for idx_z, ((bi, gi, aid), dec) in enumerate(zip(flat_zoom_items, zdec)):
                            state1_h[bi, gi] = zfused["h_fused"][idx_z].to(state1_h.dtype)
                            state1_logits[bi, gi] = zfused["geocell_logits"][idx_z].to(state1_logits.dtype)
                            m = batch_metas[bi]
                            sc = float(geoguessr_score(haversine_km(dec["pred_lat"], dec["pred_lon"], float(m["latitude"]), float(m["longitude"]))))
                            rollout_scores[bi][gi] = sc
                            if bi not in best_zoom_per_img or sc > best_zoom_per_img[bi][0]:
                                best_zoom_per_img[bi] = (sc, zh_ov[idx_z], zh_crop[idx_z], zcoord_t[idx_z])

                    if num_turns >= 2:
                        flat_patches = ov_out["patch_tokens"].detach().unsqueeze(1).expand(-1, args.group_size, -1, -1).reshape(
                            len(batch_imgs) * args.group_size, ov_out["patch_tokens"].shape[1], ov_out["patch_tokens"].shape[2]
                        )
                        flat_logits1 = state1_logits.reshape(len(batch_imgs) * args.group_size, -1)
                        flat_prev = g_actions.reshape(-1).tolist()
                        p_logits2 = az_model.policy_logits(flat_patches, flat_logits1, prev_actions=flat_prev).reshape(
                            len(batch_imgs), args.group_size, -1
                        )
                        dist2 = torch.distributions.Categorical(logits=p_logits2.float())
                        g_actions2 = dist2.sample()  # [B, G]
                        old_lp2 = dist2.log_prob(g_actions2).detach()
                        t1_zoomed = g_actions != 0
                        flat_t2_items: list[tuple[int, int, int]] = []
                        for bi in range(len(batch_imgs)):
                            if bool(confident_mask[bi]):
                                continue
                            for gi in range(args.group_size):
                                if not bool(t1_zoomed[bi, gi].item()):
                                    continue
                                aid2 = int(g_actions2[bi, gi].item())
                                if aid2 != 0:
                                    flat_t2_items.append((bi, gi, aid2))
                        if flat_t2_items:
                            zcoord2_t = torch.tensor([action_to_box_coords(x[2]) for x in flat_t2_items], dtype=torch.float32, device=device)
                            zmask2_t = torch.ones(len(flat_t2_items), dtype=torch.float32, device=device)
                            zh_prev2 = torch.stack([state1_h[x[0], x[1]] for x in flat_t2_items], dim=0).detach()
                            zh_crop2 = _encode_deduped_crops(az_model, batch_imgs, flat_t2_items, args.image_size, device, use_bf16)
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                zfused2 = az_model.fuse_from_features(zh_prev2, zh_crop2, zcoord2_t, zmask2_t)
                            zprobs2 = torch.softmax(zfused2["geocell_logits"].float(), dim=-1).cpu().numpy()
                            zoffs2 = zfused2["offsets"].float().cpu().numpy()
                            zdec2 = decode_predictions(zprobs2, zoffs2, table, top_k=1)
                            for idx_z, ((bi, gi, aid2), dec) in enumerate(zip(flat_t2_items, zdec2)):
                                m = batch_metas[bi]
                                sc2 = float(geoguessr_score(haversine_km(dec["pred_lat"], dec["pred_lon"], float(m["latitude"]), float(m["longitude"]))))
                                rollout_scores[bi][gi] = sc2
                                if bi not in best_zoom_per_img or sc2 > best_zoom_per_img[bi][0]:
                                    best_zoom_per_img[bi] = (sc2, zh_prev2[idx_z], zh_crop2[idx_z], zcoord2_t[idx_z])

                    adv_rows, mean_rewards = [], []
                    for bi in range(len(batch_imgs)):
                        if bool(confident_mask[bi]):
                            rw = [1.0 if int(g_actions[bi, gi].item()) == 0 else 0.0 for gi in range(args.group_size)]
                        else:
                            used_z = [int(g_actions[bi, gi].item()) != 0 for gi in range(args.group_size)]
                            rw = compute_grpo_zoom_rewards(rollout_scores[bi], [ov_scores[bi]] * args.group_size, used_z, zoom_cost=args.zoom_cost)
                        mean_rewards.append(sum(rw) / len(rw))
                        arr_rw = np.array(rw, dtype=np.float32)
                        std_rw = float(arr_rw.std())
                        adv_rows.append(((arr_rw - float(arr_rw.mean())) / (std_rw + 1e-6)).tolist() if std_rw > 1e-6 else [0.0] * args.group_size)

                    adv_t = torch.tensor(adv_rows, dtype=torch.float32, device=device)
                    new_lp = dist.log_prob(g_actions.transpose(0, 1)).transpose(0, 1)
                    ent_term = dist.entropy()
                    if num_turns >= 2:
                        hard_row_mask = torch.tensor([0.0 if bool(c) else 1.0 for c in confident_mask], dtype=torch.float32, device=device).unsqueeze(1)
                        t1_mask_f = (g_actions != 0).float() * hard_row_mask
                        new_lp = new_lp + t1_mask_f * dist2.log_prob(g_actions2)
                        old_log_probs = old_log_probs + t1_mask_f * old_lp2
                        ent_term = ent_term + t1_mask_f * dist2.entropy()
                    ratio = torch.exp(new_lp - old_log_probs)
                    clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()
                    ent_loss = -args.entropy_coef * ent_term.mean()
                    loss = pg_loss + ent_loss

                    if best_zoom_per_img:
                        b_idxs = sorted(best_zoom_per_img.keys())
                        b_h_prev = torch.stack([best_zoom_per_img[bi][1] for bi in b_idxs], dim=0).detach()
                        b_h_crop = torch.stack([best_zoom_per_img[bi][2] for bi in b_idxs], dim=0).detach()
                        b_coords = torch.stack([best_zoom_per_img[bi][3] for bi in b_idxs], dim=0)
                        b_mask = torch.ones(len(b_idxs), dtype=torch.float32, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            b_fused = az_model.fuse_from_features(b_h_prev, b_h_crop, b_coords, b_mask)
                            f_loss = _compute_supervised_loss(
                                b_fused, gt_lats[b_idxs], gt_lons[b_idxs], cell_xyz, targets_t[b_idxs],
                                nbr_ids_t, nbr_probs_t, country_t[b_idxs], offset_t[b_idxs],
                                soft_w=0.4, geo_w=0.6,
                            )
                        loss = loss + 0.25 * f_loss

                    (loss / max(1, args.grad_accum)).backward()
                    loss_val = float(loss.detach())
                    zoom_frac = sum(int(a != 0) for a in g_actions.reshape(-1).tolist()) / max(1, g_actions.numel())
                    extra = {"mean_reward": round(float(np.mean(mean_rewards)), 4), "zoom_frac": round(zoom_frac, 3)}

                step += 1
                if step % max(1, args.grad_accum) == 0:
                    torch.nn.utils.clip_grad_norm_(az_model.parameters(), 1.0)
                    mult = cosine_lr_multiplier(step, warmup_steps, total_steps_est, min_lr_ratio=0.1)
                    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                        pg["lr"] = base_lr * mult
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                append_jsonl(log_path, {"step": step, "loss": round(loss_val, 5), **extra})
                if step == 1 or step % 20 == 0:
                    print(f"[{args.stage}] step={step} loss={loss_val:.4f} {extra} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
                if step % 25 == 0:
                    watchdog.check_or_abort()
                if args.eval_every > 0 and step % args.eval_every == 0:
                    _run_val()

                batch_imgs.clear()
                batch_metas.clear()
                if args.max_steps > 0 and step >= args.max_steps:
                    break
                if args.max_wall_minutes > 0 and (time.perf_counter() - t0) >= args.max_wall_minutes * 60.0:
                    break
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if args.max_wall_minutes > 0 and (time.perf_counter() - t0) >= args.max_wall_minutes * 60.0:
                break

        _run_val()
        if not best_path.exists():
            _save_az_checkpoint(best_path, az_model, ckpt_base, metrics=None)
            upload_file(best_path, args.gcs_out)
    except BudgetExceededError as exc:
        aborted = True
        print(f"ABORTED {args.stage}: {exc}")

    upload_file(log_path, args.gcs_out)
    summary = {
        "stage": args.stage,
        "steps": step,
        "best_val_score": best_val_score,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "est_run_cad": round(watchdog.run_spend_cad(), 4),
        "aborted_for_budget": aborted,
    }
    summary_path = args.out_dir / f"{args.stage}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    upload_file(summary_path, args.gcs_out)
    if aborted:
        raise SystemExit(42)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = train_active_zoom(args)
    print(f"Active-Zoom {args.stage} complete: {summary}")


if __name__ == "__main__":
    main()
