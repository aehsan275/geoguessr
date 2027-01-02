import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data.transforms import SIGLIP_IMAGE_SIZE, transform_image
from detective.zoom_env import crop_native_resolution
from instinct.active_zoom import ZOOM_ACTION_GRID, action_to_box_coords
from instinct.eval_active_zoom import load_active_zoom_checkpoint
from instinct.geo_targets import GeocellTable, decode_predictions, load_geocell_table
from instinct.knn_retrieval import blend_knn_logits
from serve.hf_weights import DEFAULT_HF_REPO_ID, ensure_local_artifacts


def apply_openguessr_hud_crop(im: Image.Image) -> Image.Image:
    """Crop out OpenGuessr HUD bars so the panorama matches training framing."""
    w, h = im.size
    return im.crop((int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.68 * h)))


def extract_multicrop_tiles(
    im: Image.Image,
    aspect_hi: float = 1.4,
    aspect_lo: float = 0.7,
) -> list[tuple[Image.Image, tuple[float, float, float, float]]]:
    """Return 3 overlapping square crops for wide/tall uploads, else `[im]`."""
    w, h = im.size
    if w <= 0 or h <= 0:
        return [(im, (0.0, 0.0, 1.0, 1.0))]
    aspect = float(w) / float(h)
    if aspect > aspect_hi:
        side = h
        max_x = max(0, w - side)
        xs = [0, max_x // 2, max_x]
        return [
            (im.crop((x, 0, x + side, side)), (x / w, 0.0, (x + side) / w, 1.0))
            for x in xs
        ]
    if aspect < aspect_lo:
        side = w
        max_y = max(0, h - side)
        ys = [0, max_y // 2, max_y]
        return [
            (im.crop((0, y, side, y + side)), (0.0, y / h, 1.0, (y + side) / h))
            for y in ys
        ]
    return [(im, (0.0, 0.0, 1.0, 1.0))]


def predict_image(
    az_model,
    image: Image.Image,
    table: GeocellTable,
    image_size: int = SIGLIP_IMAGE_SIZE,
    hud_crop: bool = False,
    device: str = "cpu",
    index=None,
    meta_gids: np.ndarray | None = None,
    knn_beta: float = 0.0,
    knn_tau_sim: float = 0.1,
    knn_top_k: int = 16,
    knn_temp: float = 1.0,
    decode_mode: str = "bayes",
    temperature: float = 0.85,
) -> dict:
    """Run 2-turn Active-Zoom V2 (+ optional FAISS kNN) inference on a single PIL image."""
    import torch

    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    work_im = apply_openguessr_hud_crop(image.convert("RGB")) if hud_crop else image.convert("RGB")
    tiles = extract_multicrop_tiles(work_im)
    if len(tiles) > 1:
        tile_arr = np.stack([transform_image(t_im, train=False, size=image_size) for t_im, _ in tiles], axis=0)
        ov_t = torch.from_numpy(tile_arr).to(device)
    else:
        ov_t = torch.from_numpy(transform_image(work_im, train=False, size=image_size)).unsqueeze(0).to(device)
    num_turns = max(1, int(getattr(az_model.az_config, "num_zoom_turns", 1)))

    az_model.eval()
    with torch.inference_mode():
        ov_out = az_model.encode_overview(ov_t)
        if len(tiles) > 1:
            center_idx = len(tiles) // 2
            h_state = ov_out["h_ov"][center_idx : center_idx + 1]
            patch_tokens = ov_out["patch_tokens"][center_idx : center_idx + 1]
            logits = ov_out["geocell_logits"].mean(dim=0, keepdim=True)
            offsets = ov_out["offsets"].mean(dim=0, keepdim=True)
            h_ov_for_knn = h_state
        else:
            h_state = ov_out["h_ov"]
            patch_tokens = ov_out["patch_tokens"]
            logits = ov_out["geocell_logits"]
            offsets = ov_out["offsets"]
            h_ov_for_knn = ov_out["h_ov"]

        actions: list[int] = []
        prev_actions: list[int] | None = None
        for _ in range(num_turns):
            p_logits = az_model.policy_logits(patch_tokens, logits, prev_actions=prev_actions)
            aid = int(p_logits.argmax(dim=-1).item())
            actions.append(aid)
            if aid == 0:
                break
            crop_im = crop_native_resolution(work_im, ZOOM_ACTION_GRID[aid])
            crop_t = torch.from_numpy(transform_image(crop_im, train=False, size=image_size)).unsqueeze(0).to(device)
            box_t = torch.tensor([action_to_box_coords(aid)], dtype=torch.float32, device=device)
            mask_t = torch.ones((1,), dtype=torch.float32, device=device)
            fused = az_model.step_fuse(h_state, crop_t, box_t, mask_t)
            h_state = fused["h_fused"]
            logits = fused["geocell_logits"]
            offsets = fused["offsets"]
            prev_actions = [aid]

        logits_np = logits.float().cpu().numpy()
        off_np = offsets.float().cpu().numpy()
        if index is not None and meta_gids is not None and knn_beta > 0.0:
            h_norm = h_ov_for_knn.float()
            h_norm = h_norm / h_norm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sims, idxs = index.search(np.ascontiguousarray(h_norm.cpu().numpy(), dtype=np.float32), int(knn_top_k))
            blended_logp = blend_knn_logits(
                logits_np,
                sims,
                meta_gids[idxs],
                num_geocells=table.num_geocells,
                beta=knn_beta,
                tau_sim=knn_tau_sim,
                temp=knn_temp,
            )
            probs = np.exp(blended_logp)
            probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        else:
            logits_f = logits.float()
            if temperature != 1.0:
                logits_f = logits_f / float(temperature)
            probs = torch.softmax(logits_f, dim=-1).cpu().numpy()

    dec = decode_predictions(probs, off_np, table, top_k=5, mode=decode_mode)[0]
    dec["actions"] = actions
    dec["multicrop_tiles"] = len(tiles)
    return dec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run single-image Active-Zoom V2 (+ optional FAISS kNN) prediction.")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--geocells", type=Path, default=None)
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO_ID)
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--hud-crop", action="store_true")
    p.add_argument("--index-dir", type=Path, default=None)
    p.add_argument("--knn-beta", type=float, default=0.0)
    p.add_argument("--knn-tau-sim", type=float, default=0.1)
    p.add_argument("--knn-top-k", type=int, default=16)
    p.add_argument("--knn-temp", type=float, default=1.0)
    p.add_argument("--decode-mode", choices=("argmax", "bayes"), default="bayes")
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ckpt, geocells = ensure_local_artifacts(
        args.checkpoint,
        args.geocells,
        repo_id=args.hf_repo,
        auto_download=not args.no_download,
    )
    table = load_geocell_table(geocells)
    az_model, _ = load_active_zoom_checkpoint(ckpt, device=device)

    index = None
    meta_gids = None
    if args.index_dir is not None and args.knn_beta > 0.0:
        import faiss

        index = faiss.read_index(str(args.index_dir / "knn_2m5.faiss"))
        meta = np.load(args.index_dir / "knn_2m5_meta.npz")
        meta_gids = meta["geocell_id"]

    with Image.open(args.image) as im:
        res = predict_image(
            az_model,
            im,
            table,
            hud_crop=args.hud_crop,
            device=device,
            index=index,
            meta_gids=meta_gids,
            knn_beta=args.knn_beta,
            knn_tau_sim=args.knn_tau_sim,
            knn_top_k=args.knn_top_k,
            knn_temp=args.knn_temp,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
        )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
