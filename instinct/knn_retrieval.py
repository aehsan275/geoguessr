import argparse
import json
from pathlib import Path

import numpy as np

from common.geo import geoguessr_score, haversine_km
from data.dataset import iter_tar_samples, make_torch_dataloader
from data.transforms import SIGLIP_IMAGE_SIZE, transform_image
from instinct.eval_active_zoom import load_active_zoom_checkpoint
from instinct.geo_targets import GeocellAssigner, GeocellTable, decode_predictions, load_geocell_table
from instinct.metrics import compute_geolocation_metrics


def blend_knn_logits(
    model_logits: np.ndarray,
    sim_scores: np.ndarray,
    neighbor_gids: np.ndarray,
    num_geocells: int,
    beta: float = 0.5,
    tau_sim: float = 0.05,
    temp: float = 1.0,
) -> np.ndarray:
    """Blend temperature-calibrated model log-probabilities with kernel-weighted kNN log-probabilities."""
    logits_f = np.asarray(model_logits, dtype=np.float64) / max(1e-6, float(temp))
    shifted = logits_f - logits_f.max(axis=1, keepdims=True)
    log_p_model = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    if beta <= 0.0:
        return log_p_model

    sims = np.asarray(sim_scores, dtype=np.float64)
    gids = np.asarray(neighbor_gids, dtype=np.int64)
    tau = max(1e-6, float(tau_sim))

    scaled = (sims - sims.max(axis=1, keepdims=True)) / tau
    w = np.exp(scaled)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    bsz = logits_f.shape[0]
    p_knn = np.zeros((bsz, num_geocells), dtype=np.float64)
    for bi in range(bsz):
        np.add.at(p_knn[bi], gids[bi], w[bi])
    return log_p_model + float(beta) * np.log(p_knn + 1e-6)


def extract_overview_embeddings(
    az_model,
    tar_paths: list[Path],
    table: GeocellTable,
    batch_size: int = 128,
    device: str = "cuda",
    image_size: int = SIGLIP_IMAGE_SIZE,
    max_samples: int = 0,
    num_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract L2-normalized `h_ov` embeddings and `(geocell_id, lat, lon)` metadata from shards."""
    import time
    import torch

    az_model.eval()
    assigner = GeocellAssigner(table)
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    eff_workers = int(num_workers) if (num_workers is not None and num_workers >= 0) else (8 if device == "cuda" else 0)
    loader = make_torch_dataloader(
        tar_paths,
        batch_size=max(1, int(batch_size)),
        train=False,
        size=int(image_size),
        num_workers=eff_workers,
    )

    emb_chunks: list[np.ndarray] = []
    gid_chunks: list[np.ndarray] = []
    lat_chunks: list[np.ndarray] = []
    lon_chunks: list[np.ndarray] = []
    extracted = 0
    next_log = 50_000
    t0 = time.perf_counter()

    with torch.inference_mode():
        for batch in loader:
            imgs = batch["images"].to(device, non_blocking=(device == "cuda"))
            bsz = int(imgs.shape[0])
            if max_samples > 0 and extracted + bsz > max_samples:
                keep = max_samples - extracted
                if keep <= 0:
                    break
                imgs = imgs[:keep]
                lats = np.asarray([float(x) for x in batch["lats"][:keep]], dtype=np.float64)
                lons = np.asarray([float(x) for x in batch["lons"][:keep]], dtype=np.float64)
                countries = [str(x) for x in batch["countries"][:keep]]
                bsz = keep
            else:
                lats = np.asarray([float(x) for x in batch["lats"]], dtype=np.float64)
                lons = np.asarray([float(x) for x in batch["lons"]], dtype=np.float64)
                countries = [str(x) for x in batch["countries"]]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ov_out = az_model.encode_overview(imgs)
                h = ov_out["h_ov"].float()
                h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            emb_chunks.append(h.cpu().numpy().astype(np.float32))
            gids, _, _ = assigner.assign_batch(lats, lons, countries)
            gid_chunks.append(gids.astype(np.int32))
            lat_chunks.append(lats.astype(np.float32))
            lon_chunks.append(lons.astype(np.float32))
            extracted += bsz
            if extracted >= next_log:
                dt = max(1e-6, time.perf_counter() - t0)
                print(f"[knn build] extracted={extracted} elapsed={dt:.1f}s imgs/s={extracted / dt:.1f}", flush=True)
                next_log += 50_000
            if max_samples > 0 and extracted >= max_samples:
                break

    if not emb_chunks:
        raise ValueError("No samples found in tar_paths for embedding extraction")
    dt = max(1e-6, time.perf_counter() - t0)
    print(f"[knn build] DONE extracted={extracted} elapsed={dt:.1f}s imgs/s={extracted / dt:.1f}", flush=True)
    return (
        np.concatenate(emb_chunks, axis=0),
        np.concatenate(gid_chunks, axis=0),
        np.concatenate(lat_chunks, axis=0),
        np.concatenate(lon_chunks, axis=0),
    )


def build_faiss_index(
    embeddings: np.ndarray,
    gids: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    out_dir: Path,
    factory_str: str = "IVF4096,PQ64",
    train_sample_size: int = 250_000,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Build and save a FAISS inner-product index and metadata `.npz`."""
    import faiss

    out_dir.mkdir(parents=True, exist_ok=True)
    embs = np.ascontiguousarray(embeddings, dtype=np.float32)
    n, dim = embs.shape
    index = faiss.index_factory(dim, factory_str, faiss.METRIC_INNER_PRODUCT)

    rng = np.random.default_rng(seed)
    n_train = min(n, max(1, int(train_sample_size)))
    if n_train < n:
        train_idx = rng.choice(n, size=n_train, replace=False)
        train_vecs = np.ascontiguousarray(embs[train_idx], dtype=np.float32)
    else:
        train_vecs = embs
    if not index.is_trained:
        index.train(train_vecs)
    index.add(embs)

    faiss_path = out_dir / "knn_2m5.faiss"
    meta_path = out_dir / "knn_2m5_meta.npz"
    faiss.write_index(index, str(faiss_path))
    np.savez(meta_path, geocell_id=gids.astype(np.int32), lat=lats.astype(np.float32), lon=lons.astype(np.float32))
    return faiss_path, meta_path


def _collect_eval_predictions(
    az_model,
    tar_paths: list[Path],
    table: GeocellTable,
    use_policy: bool = True,
    batch_size: int = 32,
    device: str = "cuda",
    image_size: int = SIGLIP_IMAGE_SIZE,
    max_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Run overview or Active-Zoom policy forward pass and return embeddings, logits, offsets, and metas."""
    import torch
    from instinct.active_zoom import ZOOM_ACTION_GRID
    from instinct.eval_active_zoom import _crop_box_to_tensor

    az_model.eval()
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    num_turns = max(1, int(getattr(az_model.az_config, "num_zoom_turns", 1)))

    embs_all, logits_all, offs_all, metas_all = [], [], [], []
    batch_imgs, batch_metas = [], []

    def _flush() -> None:
        if not batch_imgs:
            return
        ov_arr = np.stack([transform_image(im, train=False, size=image_size) for im in batch_imgs], axis=0)
        ov_t = torch.from_numpy(ov_arr).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ov_out = az_model.encode_overview(ov_t)
            h_norm = ov_out["h_ov"].float()
            h_norm = h_norm / h_norm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            logits_np = ov_out["geocell_logits"].float().cpu().numpy()
            offs_np = ov_out["offsets"].float().cpu().numpy()

            if use_policy:
                p1 = az_model.policy_logits(ov_out["patch_tokens"], ov_out["geocell_logits"])
                aids1 = p1.argmax(dim=-1).cpu().tolist()
                z_idx = [i for i, a in enumerate(aids1) if int(a) != 0]
                if z_idx:
                    c1 = torch.from_numpy(
                        np.stack([_crop_box_to_tensor(batch_imgs[i], ZOOM_ACTION_GRID[aids1[i]], image_size) for i in z_idx], axis=0)
                    ).to(device)
                    b1 = torch.tensor(
                        [[ZOOM_ACTION_GRID[aids1[i]].x1 / 1000.0, ZOOM_ACTION_GRID[aids1[i]].y1 / 1000.0, ZOOM_ACTION_GRID[aids1[i]].x2 / 1000.0, ZOOM_ACTION_GRID[aids1[i]].y2 / 1000.0] for i in z_idx],
                        dtype=torch.float32,
                        device=device,
                    )
                    m1 = torch.ones(len(z_idx), dtype=torch.float32, device=device)
                    f1 = az_model.step_fuse(ov_out["h_ov"][z_idx], c1, b1, m1)
                    z_logits = f1["geocell_logits"].float().cpu().numpy()
                    z_offs = f1["offsets"].float().cpu().numpy()
                    if num_turns >= 2:
                        p2 = az_model.policy_logits(
                            ov_out["patch_tokens"][z_idx],
                            f1["geocell_logits"],
                            prev_actions=[aids1[i] for i in z_idx],
                        )
                        aids2 = p2.argmax(dim=-1).cpu().tolist()
                        t2_loc = [k for k, a in enumerate(aids2) if int(a) != 0]
                        if t2_loc:
                            c2 = torch.from_numpy(
                                np.stack([_crop_box_to_tensor(batch_imgs[z_idx[k]], ZOOM_ACTION_GRID[aids2[k]], image_size) for k in t2_loc], axis=0)
                            ).to(device)
                            b2 = torch.tensor(
                                [[ZOOM_ACTION_GRID[aids2[k]].x1 / 1000.0, ZOOM_ACTION_GRID[aids2[k]].y1 / 1000.0, ZOOM_ACTION_GRID[aids2[k]].x2 / 1000.0, ZOOM_ACTION_GRID[aids2[k]].y2 / 1000.0] for k in t2_loc],
                                dtype=torch.float32,
                                device=device,
                            )
                            m2 = torch.ones(len(t2_loc), dtype=torch.float32, device=device)
                            f2 = az_model.step_fuse(f1["h_fused"][t2_loc], c2, b2, m2)
                            z2_logits = f2["geocell_logits"].float().cpu().numpy()
                            z2_offs = f2["offsets"].float().cpu().numpy()
                            for idx2, lk in enumerate(t2_loc):
                                z_logits[lk] = z2_logits[idx2]
                                z_offs[lk] = z2_offs[idx2]
                    for lk, orig_i in enumerate(z_idx):
                        logits_np[orig_i] = z_logits[lk]
                        offs_np[orig_i] = z_offs[lk]

        embs_all.append(h_norm.cpu().numpy().astype(np.float32))
        logits_all.append(logits_np)
        offs_all.append(offs_np)
        metas_all.extend(batch_metas)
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

    return (
        np.concatenate(embs_all, axis=0),
        np.concatenate(logits_all, axis=0),
        np.concatenate(offs_all, axis=0),
        metas_all,
    )


def _score_blended(
    logits: np.ndarray,
    offsets: np.ndarray,
    sims: np.ndarray,
    nbr_gids: np.ndarray,
    metas: list[dict],
    table: GeocellTable,
    beta: float,
    tau_sim: float,
    top_k: int,
    temp: float = 1.0,
    alpha_coord: float = 0.0,
    nbr_lats: np.ndarray | None = None,
    nbr_lons: np.ndarray | None = None,
    decode_mode: str = "bayes",
) -> dict:
    blended_logp = blend_knn_logits(
        logits,
        sims[:, :top_k],
        nbr_gids[:, :top_k],
        num_geocells=table.num_geocells,
        beta=beta,
        tau_sim=tau_sim,
        temp=temp,
    )
    probs = np.exp(blended_logp)
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    decoded = decode_predictions(probs, offsets, table, top_k=5, mode=decode_mode)

    use_coord_refine = alpha_coord > 0.0 and nbr_lats is not None and nbr_lons is not None
    if use_coord_refine:
        from common.geo import latlon_to_xyz, xyz_to_latlon

        s_sub = np.asarray(sims[:, :top_k], dtype=np.float64)
        tau = max(1e-6, float(tau_sim))
        w_sub = np.exp((s_sub - s_sub.max(axis=1, keepdims=True)) / tau)
        g_sub = np.asarray(nbr_gids[:, :top_k], dtype=np.int64)
        lat_sub = np.asarray(nbr_lats[:, :top_k], dtype=np.float64)
        lon_sub = np.asarray(nbr_lons[:, :top_k], dtype=np.float64)

    preds = []
    for bi, (pred, meta) in enumerate(zip(decoded, metas)):
        if use_coord_refine:
            mask = g_sub[bi] == int(pred["pred_geocell_id"])
            if mask.any():
                wm = w_sub[bi, mask]
                wm = wm / np.maximum(wm.sum(), 1e-12)
                nx, ny, nz = latlon_to_xyz(lat_sub[bi, mask], lon_sub[bi, mask])
                kx, ky, kz = float((wm * nx).sum()), float((wm * ny).sum()), float((wm * nz).sum())
                px, py, pz = latlon_to_xyz(float(pred["pred_lat"]), float(pred["pred_lon"]))
                bx = (1.0 - float(alpha_coord)) * float(px) + float(alpha_coord) * kx
                by = (1.0 - float(alpha_coord)) * float(py) + float(alpha_coord) * ky
                bz = (1.0 - float(alpha_coord)) * float(pz) + float(alpha_coord) * kz
                rlat, rlon = xyz_to_latlon(bx, by, bz)
                pred["pred_lat"] = round(float(rlat), 5)
                pred["pred_lon"] = round(float(rlon), 5)

        d_km = haversine_km(pred["pred_lat"], pred["pred_lon"], float(meta["latitude"]), float(meta["longitude"]))
        pred["id"] = str(meta["id"])
        pred["distance_km"] = round(d_km, 2)
        pred["score_5000"] = round(geoguessr_score(d_km), 2)
        preds.append(pred)
    lats = np.array([float(m["latitude"]) for m in metas], dtype=np.float64)
    lons = np.array([float(m["longitude"]) for m in metas], dtype=np.float64)
    countries = [str(m["country_iso2"]) for m in metas]
    return compute_geolocation_metrics(preds, lats, lons, countries)


def _score_ensemble_knn_probs(
    logits_a: np.ndarray,
    offsets_a: np.ndarray,
    logits_b: np.ndarray,
    offsets_b: np.ndarray,
    sims: np.ndarray,
    nbr_gids: np.ndarray,
    metas: list[dict],
    table: GeocellTable,
    weight_b: float,
    beta: float,
    tau_sim: float,
    top_k: int,
    temp: float = 0.85,
    decode_mode: str = "bayes",
) -> dict:
    """Blend 2-backbone calibrated probabilities with optional FAISS kNN log-prior and decode."""
    from instinct.ensemble import blend_ensemble_probs

    probs_ens, offs_ens = blend_ensemble_probs(
        logits_a, offsets_a, logits_b, offsets_b, weight_b=weight_b, temp_a=temp, temp_b=temp
    )
    if beta > 0.0:
        s_sub = np.asarray(sims[:, :top_k], dtype=np.float64)
        g_sub = np.asarray(nbr_gids[:, :top_k], dtype=np.int64)
        tau = max(1e-6, float(tau_sim))
        w = np.exp((s_sub - s_sub.max(axis=1, keepdims=True)) / tau)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        p_knn = np.zeros_like(probs_ens, dtype=np.float64)
        for bi in range(probs_ens.shape[0]):
            np.add.at(p_knn[bi], g_sub[bi], w[bi])
        log_p = np.log(np.maximum(probs_ens, 1e-12)) + float(beta) * np.log(p_knn + 1e-6)
        log_p -= log_p.max(axis=1, keepdims=True)
        probs = np.exp(log_p)
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    else:
        probs = probs_ens

    decoded = decode_predictions(probs, offs_ens, table, top_k=5, mode=decode_mode)
    preds = []
    for pred, meta in zip(decoded, metas):
        d_km = haversine_km(pred["pred_lat"], pred["pred_lon"], float(meta["latitude"]), float(meta["longitude"]))
        pred["id"] = str(meta["id"])
        pred["distance_km"] = round(d_km, 2)
        pred["score_5000"] = round(geoguessr_score(d_km), 2)
        preds.append(pred)
    lats = np.array([float(m["latitude"]) for m in metas], dtype=np.float64)
    lons = np.array([float(m["longitude"]) for m in metas], dtype=np.float64)
    countries = [str(m["country_iso2"]) for m in metas]
    return compute_geolocation_metrics(preds, lats, lons, countries)


def tune_and_eval_knn(
    az_model,
    index,
    meta_gids: np.ndarray,
    table: GeocellTable,
    val_tar: Path,
    test_tar: Path | None = None,
    nprobe: int = 32,
    batch_size: int = 32,
    device: str = "cuda",
    image_size: int = SIGLIP_IMAGE_SIZE,
    meta_lats: np.ndarray | None = None,
    meta_lons: np.ndarray | None = None,
    decode_mode: str = "bayes",
    temperature: float = 0.85,
    ensemble_model=None,
    ensemble_image_size: int = SIGLIP_IMAGE_SIZE,
    ensemble_is_az: bool = False,
) -> dict:
    """Tune kNN/ensemble weights strictly on `val_tar` and evaluate once on `test_tar` (or return `val`)."""
    if hasattr(index, "nprobe"):
        index.nprobe = int(nprobe)

    val_paths = sorted(val_tar.glob("*.tar")) if val_tar.is_dir() else [val_tar]
    val_embs, val_ov_logits, val_ov_offs, val_metas = _collect_eval_predictions(
        az_model, val_paths, table, use_policy=False, batch_size=batch_size, device=device, image_size=image_size
    )
    val_sims, val_idx = index.search(np.ascontiguousarray(val_embs, dtype=np.float32), 64)
    val_nbr_gids = meta_gids[val_idx]
    val_nbr_lats = meta_lats[val_idx] if meta_lats is not None else None
    val_nbr_lons = meta_lons[val_idx] if meta_lons is not None else None

    best_cfg = {"beta": 0.0, "tau_sim": 0.05, "top_k": 32, "temp": float(temperature), "alpha_coord": 0.0}
    best_val_score = -1.0
    for temp in (0.70, 0.85, 1.0):
        for top_k in (16, 32, 64):
            for tau_sim in (0.05, 0.10):
                for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
                    m = _score_blended(
                        val_ov_logits, val_ov_offs, val_sims, val_nbr_gids, val_metas, table,
                        beta, tau_sim, top_k, temp=temp, decode_mode=decode_mode,
                    )
                    if m["mean_score_5000"] > best_val_score:
                        best_val_score = m["mean_score_5000"]
                        best_cfg = {"beta": beta, "tau_sim": tau_sim, "top_k": top_k, "temp": temp, "alpha_coord": 0.0}

    report: dict = {
        "decode_mode": decode_mode,
        "image_size": int(image_size),
        "best_knn_cfg": best_cfg,
        "val": {
            "overview": _score_blended(
                val_ov_logits, val_ov_offs, val_sims, val_nbr_gids, val_metas, table,
                0.0, 0.05, 32, temp=temperature, decode_mode=decode_mode,
            ),
            "overview_knn": _score_blended(
                val_ov_logits, val_ov_offs, val_sims, val_nbr_gids, val_metas, table,
                nbr_lats=val_nbr_lats, nbr_lons=val_nbr_lons, decode_mode=decode_mode, **best_cfg,
            ),
        },
    }

    if ensemble_model is not None:
        from instinct.ensemble import collect_model_outputs

        ens_out = collect_model_outputs(
            ensemble_model, val_paths, image_size=ensemble_image_size,
            batch_size=batch_size, num_workers=(2 if device == "cuda" else 0), device=device, is_active_zoom=ensemble_is_az,
        )
        best_ens_cfg = {"weight_b": 0.5, "beta": 0.0, "tau_sim": 0.10, "top_k": 32, "temp": float(temperature)}
        best_ens_score = -1.0
        best_ens_only = None
        for temp in (0.70, 0.85):
            for wb in (0.3, 0.4, 0.5, 0.6, 0.7):
                m_only = _score_ensemble_knn_probs(
                    ens_out["logits"], ens_out["offsets"], val_ov_logits, val_ov_offs,
                    val_sims, val_nbr_gids, val_metas, table,
                    weight_b=wb, beta=0.0, tau_sim=0.10, top_k=32, temp=temp, decode_mode=decode_mode,
                )
                if best_ens_only is None or m_only["mean_score_5000"] > best_ens_only["mean_score_5000"]:
                    best_ens_only = m_only
                for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
                    for tau_sim in (0.05, 0.10):
                        m = _score_ensemble_knn_probs(
                            ens_out["logits"], ens_out["offsets"], val_ov_logits, val_ov_offs,
                            val_sims, val_nbr_gids, val_metas, table,
                            weight_b=wb, beta=beta, tau_sim=tau_sim, top_k=32, temp=temp, decode_mode=decode_mode,
                        )
                        if m["mean_score_5000"] > best_ens_score:
                            best_ens_score = m["mean_score_5000"]
                            best_ens_cfg = {"weight_b": wb, "beta": beta, "tau_sim": tau_sim, "top_k": 32, "temp": temp}
        report["best_ensemble_knn_cfg"] = best_ens_cfg
        report["val"]["ensemble_bayes"] = best_ens_only
        report["val"]["ensemble_knn_bayes"] = _score_ensemble_knn_probs(
            ens_out["logits"], ens_out["offsets"], val_ov_logits, val_ov_offs,
            val_sims, val_nbr_gids, val_metas, table,
            decode_mode=decode_mode, **best_ens_cfg,
        )

    if test_tar is not None:
        test_paths = sorted(test_tar.glob("*.tar")) if test_tar.is_dir() else [test_tar]
        t_embs, t_ov_logits, t_ov_offs, t_metas = _collect_eval_predictions(
            az_model, test_paths, table, use_policy=False, batch_size=batch_size, device=device, image_size=image_size
        )
        t_sims, t_idx = index.search(np.ascontiguousarray(t_embs, dtype=np.float32), 64)
        t_nbr_gids = meta_gids[t_idx]
        t_nbr_lats = meta_lats[t_idx] if meta_lats is not None else None
        t_nbr_lons = meta_lons[t_idx] if meta_lons is not None else None
        report["test"] = {
            "overview": _score_blended(
                t_ov_logits, t_ov_offs, t_sims, t_nbr_gids, t_metas, table,
                0.0, 0.05, 32, temp=temperature, decode_mode=decode_mode,
            ),
            "overview_knn": _score_blended(
                t_ov_logits, t_ov_offs, t_sims, t_nbr_gids, t_metas, table,
                nbr_lats=t_nbr_lats, nbr_lons=t_nbr_lons, decode_mode=decode_mode, **best_cfg,
            ),
        }
        if ensemble_model is not None:
            from instinct.ensemble import collect_model_outputs

            t_ens = collect_model_outputs(
                ensemble_model, test_paths, image_size=ensemble_image_size,
                batch_size=batch_size, num_workers=(2 if device == "cuda" else 0), device=device, is_active_zoom=ensemble_is_az,
            )
            ecfg = report["best_ensemble_knn_cfg"]
            report["test"]["ensemble_knn_bayes"] = _score_ensemble_knn_probs(
                t_ens["logits"], t_ens["offsets"], t_ov_logits, t_ov_offs,
                t_sims, t_nbr_gids, t_metas, table, decode_mode=decode_mode, **ecfg,
            )

    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build or evaluate 2.5M FAISS IVF-PQ visual retrieval index.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--checkpoint", type=Path, required=True)
    p_b.add_argument("--shards-dir", type=Path, required=True)
    p_b.add_argument("--extra-shards-dir", type=Path, action="append", default=[])
    p_b.add_argument("--shard-glob", default="train_*.tar")
    p_b.add_argument("--geocells", type=Path, required=True)
    p_b.add_argument("--out-dir", type=Path, default=Path("checkpoints/knn_2m5"))
    p_b.add_argument("--factory", default="IVF4096,PQ64")
    p_b.add_argument("--batch-size", type=int, default=128)
    p_b.add_argument("--num-workers", type=int, default=-1, help="-1 = auto (8 on cuda, 0 on cpu)")
    p_b.add_argument("--image-size", type=int, default=0, help="0 = auto from checkpoint config")
    p_b.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    p_e = sub.add_parser("eval")
    p_e.add_argument("--checkpoint", type=Path, required=True)
    p_e.add_argument("--ensemble-ckpt", type=Path, default=None)
    p_e.add_argument("--index-dir", type=Path, required=True)
    p_e.add_argument("--geocells", type=Path, required=True)
    p_e.add_argument("--val-tar", type=Path, required=True)
    p_e.add_argument("--test-tar", type=Path, default=None)
    p_e.add_argument("--out-metrics", type=Path, default=None)
    p_e.add_argument("--image-size", type=int, default=0, help="0 = auto from checkpoint config")
    p_e.add_argument("--decode-mode", choices=("argmax", "bayes"), default="bayes")
    p_e.add_argument("--temperature", type=float, default=0.85)
    p_e.add_argument("--batch-size", type=int, default=32)
    p_e.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    args = parser.parse_args(argv)
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    table = load_geocell_table(args.geocells)
    az_model, _ = load_active_zoom_checkpoint(args.checkpoint, device=device)
    eff_size = int(args.image_size) if args.image_size > 0 else int(
        getattr(getattr(az_model.instinct, "config", None), "image_size", SIGLIP_IMAGE_SIZE)
    )

    if args.cmd == "build":
        tar_paths = []
        patterns = [p.strip() for p in args.shard_glob.split(",") if p.strip()]
        for sdir in [args.shards_dir, *list(args.extra_shards_dir)]:
            for pat in patterns:
                tar_paths.extend(sdir.glob(pat))
        embs, gids, lats, lons = extract_overview_embeddings(
            az_model, sorted(set(tar_paths)), table, batch_size=args.batch_size, device=device,
            image_size=eff_size, num_workers=(None if args.num_workers < 0 else args.num_workers),
        )
        faiss_path, meta_path = build_faiss_index(
            embs, gids, lats, lons, args.out_dir, factory_str=args.factory
        )
        print(f"Built FAISS index ({len(embs)} vecs, image_size={eff_size}) -> {faiss_path}, {meta_path}")
    else:
        import faiss

        ens_model, ens_size, ens_is_az = None, SIGLIP_IMAGE_SIZE, False
        if args.ensemble_ckpt is not None:
            from instinct.ensemble import _load_stage1_from_checkpoint

            ens_model, ens_cfg, ens_is_az = _load_stage1_from_checkpoint(args.ensemble_ckpt, device=device)
            ens_size = int(ens_cfg.image_size)

        index = faiss.read_index(str(args.index_dir / "knn_2m5.faiss"))
        meta = np.load(args.index_dir / "knn_2m5_meta.npz")
        report = tune_and_eval_knn(
            az_model,
            index,
            meta["geocell_id"],
            table,
            args.val_tar,
            args.test_tar,
            batch_size=args.batch_size,
            device=device,
            image_size=eff_size,
            meta_lats=meta["lat"] if "lat" in meta else None,
            meta_lons=meta["lon"] if "lon" in meta else None,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
            ensemble_model=ens_model,
            ensemble_image_size=ens_size,
            ensemble_is_az=ens_is_az,
        )
        if args.out_metrics is not None:
            args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
            args.out_metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
