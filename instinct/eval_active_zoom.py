import argparse
import json
from pathlib import Path

import numpy as np

from common.geo import geoguessr_score, haversine_km
from data.dataset import iter_tar_samples
from data.transforms import SIGLIP_IMAGE_SIZE, transform_image
from detective.zoom_env import ZoomBox, crop_native_resolution, find_salient_zoom_box
from instinct.active_zoom import (
    NUM_ZOOM_ACTIONS,
    ZOOM_ACTION_GRID,
    ActiveZoomConfig,
    action_to_box_coords,
    build_active_zoom_model,
)
from instinct.geo_targets import GeocellTable, decode_predictions, load_geocell_table
from instinct.metrics import compute_geolocation_metrics
from instinct.model import InstinctConfig, build_instinct_model


def load_active_zoom_checkpoint(
    checkpoint_path: Path,
    device: str = "cpu",
    image_size: int = SIGLIP_IMAGE_SIZE,
    az_config: ActiveZoomConfig | None = None,
):
    """Load either a Stage 1 Instinct checkpoint or an Active-Zoom checkpoint."""
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = InstinctConfig.from_dict(ckpt["config"])
    base_model = build_instinct_model(cfg, pretrained=False)
    if "active_zoom_model" in ckpt:
        az_cfg = ActiveZoomConfig.from_dict(ckpt.get("az_config", {}))
        az_model = build_active_zoom_model(base_model, az_cfg)
        az_model.load_state_dict(ckpt["active_zoom_model"])
    else:
        base_model.load_state_dict(ckpt["model"])
        az_model = build_active_zoom_model(base_model, az_config or ActiveZoomConfig())
    az_model.to(device)
    az_model.eval()
    return az_model, ckpt


def _crop_box_to_tensor(pil_img, box: ZoomBox, image_size: int = SIGLIP_IMAGE_SIZE):
    crop_pil = crop_native_resolution(pil_img, box)
    return transform_image(crop_pil, train=False, size=image_size)


def _decode_mode_preds(
    probs: np.ndarray,
    offsets: np.ndarray,
    metas: list[dict],
    table: GeocellTable,
    decode_mode: str = "argmax",
) -> tuple[list[dict], list[float]]:
    decoded = decode_predictions(probs, offsets, table, top_k=5, mode=decode_mode)
    preds, scores = [], []
    for pred, meta in zip(decoded, metas):
        t_lat, t_lon = float(meta["latitude"]), float(meta["longitude"])
        d_km = haversine_km(pred["pred_lat"], pred["pred_lon"], t_lat, t_lon)
        s = geoguessr_score(d_km)
        pred["id"] = str(meta["id"])
        pred["distance_km"] = round(d_km, 2)
        pred["score_5000"] = round(s, 2)
        preds.append(pred)
        scores.append(float(s))
    return preds, scores


def evaluate_active_zoom_on_tar(
    az_model,
    tar_paths: list[Path],
    table: GeocellTable,
    modes: tuple[str, ...] = ("overview", "random_crop", "salient_crop", "policy"),
    batch_size: int = 32,
    device: str = "cuda",
    seed: int = 42,
    max_samples: int = 0,
    image_size: int = SIGLIP_IMAGE_SIZE,
    decode_mode: str = "argmax",
    temperature: float = 1.0,
) -> dict:
    """Evaluate overview, random_crop, salient_crop, and policy modes on native-res shards."""
    import torch

    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    was_training = az_model.training
    az_model.eval()
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)

    mode_preds: dict[str, list[dict]] = {m: [] for m in modes}
    mode_scores: dict[str, list[float]] = {m: [] for m in modes}
    true_lats: list[float] = []
    true_lons: list[float] = []
    true_countries: list[str] = []
    policy_zooms: list[bool] = []
    policy_turn2_zooms: list[bool] = []
    policy_helps: list[bool] = []
    num_turns = max(1, int(getattr(az_model.az_config, "num_zoom_turns", 1)))

    batch_imgs, batch_metas = [], []

    def _flush() -> None:
        if not batch_imgs:
            return
        ov_arr = np.stack([transform_image(im, train=False, size=image_size) for im in batch_imgs], axis=0)
        ov_t = torch.from_numpy(ov_arr).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ov_out = az_model.encode_overview(ov_t)
            p_logits = az_model.policy_logits(ov_out["patch_tokens"], ov_out["geocell_logits"])

        ov_logits_f = ov_out["geocell_logits"].float()
        if temperature != 1.0:
            ov_logits_f = ov_logits_f / float(temperature)
        ov_probs = torch.softmax(ov_logits_f, dim=-1).cpu().numpy()
        ov_offsets = ov_out["offsets"].float().cpu().numpy()
        ov_preds, ov_sc = _decode_mode_preds(ov_probs, ov_offsets, batch_metas, table, decode_mode=decode_mode)

        for meta in batch_metas:
            true_lats.append(float(meta["latitude"]))
            true_lons.append(float(meta["longitude"]))
            true_countries.append(str(meta["country_iso2"]))

        if "overview" in modes:
            mode_preds["overview"].extend(ov_preds)
            mode_scores["overview"].extend(ov_sc)

        for mode in modes:
            if mode == "overview":
                continue
            boxes: list[ZoomBox | None] = []
            aids_1: list[int] = []
            if mode == "random_crop":
                for _ in batch_imgs:
                    aid = int(rng.integers(1, NUM_ZOOM_ACTIONS))
                    aids_1.append(aid)
                    boxes.append(ZOOM_ACTION_GRID[aid])
            elif mode == "salient_crop":
                for im in batch_imgs:
                    aids_1.append(-1)
                    boxes.append(find_salient_zoom_box(im))
            elif mode == "policy":
                best_ids = p_logits.argmax(dim=-1).cpu().tolist()
                for aid in best_ids:
                    aids_1.append(int(aid))
                    boxes.append(ZOOM_ACTION_GRID[int(aid)])
            else:
                raise ValueError(f"Unknown eval mode: {mode}")

            zoom_idx = [i for i, b in enumerate(boxes) if b is not None]
            probs_out = ov_probs.copy()
            offsets_out = ov_offsets.copy()
            did_t2 = [False] * len(batch_imgs)
            if zoom_idx:
                crop_arr = np.stack(
                    [_crop_box_to_tensor(batch_imgs[i], boxes[i], image_size=image_size) for i in zoom_idx],
                    axis=0,
                )
                crop_t = torch.from_numpy(crop_arr).to(device)
                box_coords = torch.tensor(
                    [[boxes[i].x1 / 1000.0, boxes[i].y1 / 1000.0, boxes[i].x2 / 1000.0, boxes[i].y2 / 1000.0] for i in zoom_idx],
                    dtype=torch.float32,
                    device=device,
                )
                z_mask = torch.ones(len(zoom_idx), dtype=torch.float32, device=device)
                sub_h_ov = ov_out["h_ov"][zoom_idx]
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    fused = az_model.step_fuse(sub_h_ov, crop_t, box_coords, z_mask)
                z_logits_f = fused["geocell_logits"].float()
                if temperature != 1.0:
                    z_logits_f = z_logits_f / float(temperature)
                z_probs = torch.softmax(z_logits_f, dim=-1).cpu().numpy()
                z_offsets = fused["offsets"].float().cpu().numpy()

                if num_turns >= 2:
                    boxes_2: list[ZoomBox | None] = []
                    if mode == "random_crop":
                        for orig_i in zoom_idx:
                            aid2 = int(rng.integers(1, NUM_ZOOM_ACTIONS))
                            if aid2 == aids_1[orig_i]:
                                aid2 = (aid2 % (NUM_ZOOM_ACTIONS - 1)) + 1
                            boxes_2.append(ZOOM_ACTION_GRID[aid2])
                    elif mode == "salient_crop":
                        for _ in zoom_idx:
                            boxes_2.append(ZOOM_ACTION_GRID[74])
                    else:
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            p2_logits = az_model.policy_logits(
                                ov_out["patch_tokens"][zoom_idx],
                                fused["geocell_logits"],
                                prev_actions=[aids_1[i] for i in zoom_idx],
                            )
                        best_ids2 = p2_logits.argmax(dim=-1).cpu().tolist()
                        boxes_2 = [ZOOM_ACTION_GRID[int(aid)] for aid in best_ids2]

                    t2_local = [k for k, b in enumerate(boxes_2) if b is not None]
                    if t2_local:
                        crop2_arr = np.stack(
                            [_crop_box_to_tensor(batch_imgs[zoom_idx[k]], boxes_2[k], image_size=image_size) for k in t2_local],
                            axis=0,
                        )
                        crop2_t = torch.from_numpy(crop2_arr).to(device)
                        coords2_t = torch.tensor(
                            [[boxes_2[k].x1 / 1000.0, boxes_2[k].y1 / 1000.0, boxes_2[k].x2 / 1000.0, boxes_2[k].y2 / 1000.0] for k in t2_local],
                            dtype=torch.float32,
                            device=device,
                        )
                        mask2_t = torch.ones(len(t2_local), dtype=torch.float32, device=device)
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            fused2 = az_model.step_fuse(fused["h_fused"][t2_local], crop2_t, coords2_t, mask2_t)
                        z2_logits_f = fused2["geocell_logits"].float()
                        if temperature != 1.0:
                            z2_logits_f = z2_logits_f / float(temperature)
                        z2_probs = torch.softmax(z2_logits_f, dim=-1).cpu().numpy()
                        z2_offsets = fused2["offsets"].float().cpu().numpy()
                        for idx2, local_k in enumerate(t2_local):
                            orig_i = zoom_idx[local_k]
                            did_t2[orig_i] = True
                            z_probs[local_k] = z2_probs[idx2]
                            z_offsets[local_k] = z2_offsets[idx2]

                for local_k, orig_i in enumerate(zoom_idx):
                    probs_out[orig_i] = z_probs[local_k]
                    offsets_out[orig_i] = z_offsets[local_k]

            m_preds, m_sc = _decode_mode_preds(probs_out, offsets_out, batch_metas, table, decode_mode=decode_mode)
            mode_preds[mode].extend(m_preds)
            mode_scores[mode].extend(m_sc)
            if mode == "policy":
                for b, t2_flag, s_new, s_base in zip(boxes, did_t2, m_sc, ov_sc):
                    did_zoom = b is not None
                    policy_zooms.append(did_zoom)
                    policy_turn2_zooms.append(t2_flag)
                    if did_zoom:
                        policy_helps.append(s_new > s_base)

        batch_imgs.clear()
        batch_metas.clear()

    for idx, (img, meta) in enumerate(iter_tar_samples(tar_paths)):
        if max_samples > 0 and idx >= max_samples:
            break
        batch_imgs.append(img)
        batch_metas.append(meta)
        if len(batch_imgs) >= max(1, batch_size):
            _flush()
    _flush()

    if was_training:
        az_model.train()

    lats_arr = np.array(true_lats, dtype=np.float64)
    lons_arr = np.array(true_lons, dtype=np.float64)
    report: dict = {"count": len(true_lats), "modes": {}}
    for m in modes:
        report["modes"][m] = compute_geolocation_metrics(mode_preds[m], lats_arr, lons_arr, true_countries)

    if "policy" in modes:
        report["policy_zoom_rate"] = round(sum(policy_zooms) / max(1, len(policy_zooms)), 4)
        report["policy_turn2_zoom_rate"] = round(sum(policy_turn2_zooms) / max(1, len(policy_turn2_zooms)), 4)
        report["policy_zoom_help_rate"] = round(sum(policy_helps) / max(1, len(policy_helps)), 4) if policy_helps else 0.0
        if "overview" in modes:
            report["delta_policy_vs_overview"] = round(
                report["modes"]["policy"]["mean_score_5000"] - report["modes"]["overview"]["mean_score_5000"], 2
            )
        if "salient_crop" in modes:
            report["delta_policy_vs_salient"] = round(
                report["modes"]["policy"]["mean_score_5000"] - report["modes"]["salient_crop"]["mean_score_5000"], 2
            )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Active-Zoom model across 4 modes on .tar shards.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--geocells", type=Path, default=Path("data/splits/geocells.parquet"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=0, help="0 = auto from checkpoint config")
    parser.add_argument("--decode-mode", choices=("argmax", "bayes"), default="argmax")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-metrics", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    target_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    tar_paths = sorted(args.tar.glob("*.tar")) if args.tar.is_dir() else [args.tar]
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found at {args.tar}")

    table = load_geocell_table(args.geocells)
    az_model, _ = load_active_zoom_checkpoint(args.checkpoint, device=target_device)
    eff_size = int(args.image_size) if args.image_size > 0 else int(
        getattr(getattr(az_model.instinct, "config", None), "image_size", SIGLIP_IMAGE_SIZE)
    )
    report = evaluate_active_zoom_on_tar(
        az_model,
        tar_paths,
        table,
        batch_size=args.batch_size,
        device=target_device,
        seed=args.seed,
        max_samples=args.max_samples,
        image_size=eff_size,
        decode_mode=args.decode_mode,
        temperature=args.temperature,
    )
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
