import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from common.geo import EARTH_RADIUS_KM, latlon_to_xyz
from data.pack_images import _add_bytes_to_tar, is_valid_jpeg_bytes
from infra.gcs import upload_file, upload_files_batch
from instinct.geo_targets import GeocellAssigner, load_geocell_table

WORLD_GSV_REPO = "josefbednar/world-streetview-500k"
ACW_GSV_REPO = "josefbednar/streetview-acw-300k"
HARD_PRIORITY_COUNTRIES = frozenset(
    {
        "AR", "UY", "CL", "PE", "BO", "EC", "CO", "ZA", "BW", "SZ", "LS", "NA",
        "AU", "NZ", "ID", "MY", "PH", "TH", "KH", "LA", "LK", "BD", "BT", "MN",
        "KZ", "KG", "NG", "GH", "KE", "UG", "RW", "SN", "TN", "JO", "IL", "AE",
        "QA", "OM", "TR", "GR", "BG", "RO", "RS", "HR", "BA", "ME", "AL", "MK",
        "UA", "RU", "IS", "FO", "GL", "PR", "DO", "GT", "PA", "CR", "MX", "BR", "IN",
    }
)


def filter_hard_priority_rows(
    df: pd.DataFrame,
    common_keep_prob: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Keep 100% of `HARD_PRIORITY_COUNTRIES` and subsample common countries at `common_keep_prob`."""
    if len(df) == 0 or common_keep_prob >= 1.0:
        return df.reset_index(drop=True)
    countries = [str(c).strip().upper() if pd.notna(c) else "" for c in df["country_code"]]
    is_prio = np.array([c in HARD_PRIORITY_COUNTRIES for c in countries], dtype=bool)
    keep_common = rng.random(len(df)) < float(common_keep_prob)
    return df.loc[is_prio | keep_common].reset_index(drop=True)


def load_weakness_weights(path: Path) -> tuple[float, dict[str, float]]:
    """Load `(default_keep_prob, country_keep_probs)` from an `audit-weaknesses` weights JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    default_p = float(payload.get("default_keep_prob", 1.0))
    probs = {str(k).strip().upper(): float(v) for k, v in dict(payload.get("country_keep_probs", {})).items()}
    return default_p, probs


def filter_weakness_targeted_rows(
    df: pd.DataFrame,
    country_keep_probs: dict[str, float],
    default_keep_prob: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Subsample rows per country using empirical weakness keep-probabilities."""
    if len(df) == 0:
        return df.reset_index(drop=True)
    probs = np.array(
        [
            country_keep_probs.get(str(c).strip().upper() if pd.notna(c) else "", default_keep_prob)
            for c in df["country_code"]
        ],
        dtype=np.float64,
    )
    keep = rng.random(len(df)) < np.clip(probs, 0.0, 1.0)
    return df.loc[keep].reset_index(drop=True)


def build_val_exclusion_index(
    val_lats: np.ndarray,
    val_lons: np.ndarray,
    val_panoids: list[str] | np.ndarray,
) -> tuple[set[str], cKDTree | None]:
    """Build `(val_panoid_set, unit_sphere_kdtree)` for zero-leakage train/OOF filtering."""
    panoid_set = {str(p).strip() for p in val_panoids if str(p).strip()}
    lats = np.asarray(val_lats, dtype=np.float64)
    lons = np.asarray(val_lons, dtype=np.float64)
    if len(lats) == 0:
        return panoid_set, None
    xyz = np.column_stack(latlon_to_xyz(lats, lons)).astype(np.float64)
    return panoid_set, cKDTree(xyz)


def filter_non_leaking_rows(
    df: pd.DataFrame,
    val_panoids: set[str],
    val_tree: cKDTree | None,
    min_km: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Drop rows matching any val panoid or within `min_km` of any val coordinate."""
    if len(df) == 0:
        return df.copy(), {"dropped_panoid": 0, "dropped_spatial": 0, "min_val_km": float("inf")}

    panoids = df["panoid"].astype(str).str.strip()
    lats = df["latitude"].to_numpy(dtype=np.float64)
    lons = df["longitude"].to_numpy(dtype=np.float64)
    valid_coords = np.isfinite(lats) & np.isfinite(lons) & (lats >= -90.0) & (lats <= 90.0) & (lons >= -180.0) & (lons <= 180.0)
    panoid_ok = ~panoids.isin(val_panoids).to_numpy()
    dropped_panoid = int((~panoid_ok).sum())

    keep_mask = valid_coords & panoid_ok
    dropped_spatial = 0
    min_val_km = float("inf")
    if val_tree is not None and keep_mask.any():
        pts_xyz = np.column_stack(latlon_to_xyz(lats[keep_mask], lons[keep_mask])).astype(np.float64)
        chords, _ = val_tree.query(pts_xyz, k=1)
        dists_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chords * 0.5, 0.0, 1.0))
        spatial_ok = dists_km >= float(min_km)
        dropped_spatial = int((~spatial_ok).sum())
        if spatial_ok.any():
            min_val_km = float(dists_km[spatial_ok].min())
        keep_indices = np.flatnonzero(keep_mask)
        keep_mask[keep_indices[~spatial_ok]] = False

    stats = {
        "dropped_panoid": dropped_panoid,
        "dropped_spatial": dropped_spatial,
        "min_val_km": min_val_km,
    }
    return df.loc[keep_mask].reset_index(drop=True), stats


def assign_panoid_bucket(panoid: str, oof_mod: int = 100, oof_threshold: int = 8) -> str:
    """Deterministically map a `panoid` to `'oof'` or `'train'` so all 4 headings stay together."""
    digest = hashlib.sha256(str(panoid).strip().encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % int(oof_mod)
    return "oof" if bucket < int(oof_threshold) else "train"


def extract_jpeg_bytes(image_cell: object) -> bytes | None:
    """Extract valid JPEG bytes from a HuggingFace parquet image struct, raw bytes, or PIL Image."""
    raw: bytes | None = None
    if isinstance(image_cell, dict):
        payload = image_cell.get("bytes")
        if isinstance(payload, (bytes, bytearray, memoryview)):
            raw = bytes(payload)
    elif isinstance(image_cell, (bytes, bytearray, memoryview)):
        raw = bytes(image_cell)
    elif isinstance(image_cell, Image.Image):
        buf = io.BytesIO()
        image_cell.convert("RGB").save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    if raw is None:
        return None
    if is_valid_jpeg_bytes(raw):
        return raw
    try:
        with Image.open(io.BytesIO(raw)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=90)
            return buf.getvalue()
    except Exception:
        return None


def select_evenly_spaced_files(files: list[str], max_files: int) -> list[str]:
    """Select `max_files` sorted paths evenly spaced across `files`."""
    ordered = sorted(files)
    if max_files <= 0 or max_files >= len(ordered):
        return ordered
    indices = np.unique(np.round(np.linspace(0, len(ordered) - 1, max_files)).astype(int))
    return [ordered[int(i)] for i in indices]


def _load_parquet_df(path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return table.to_pandas()


def _pack_rows_to_tar(
    df: pd.DataFrame,
    tar_out: tarfile.TarFile,
    assigner: GeocellAssigner,
    source_name: str,
) -> tuple[int, set[str]]:
    if len(df) == 0:
        return 0, set()
    countries = [str(c).strip().upper() if pd.notna(c) else "" for c in df["country_code"]]
    gids, dlats, dlons = assigner.assign_batch(
        df["latitude"].to_numpy(dtype=np.float64),
        df["longitude"].to_numpy(dtype=np.float64),
        countries,
    )
    has_subdiv = "subdivision" in df.columns
    written = 0
    panoids: set[str] = set()
    for idx, row in enumerate(df.itertuples(index=False)):
        jpg = extract_jpeg_bytes(row.image)
        if jpg is None:
            continue
        panoid = str(getattr(row, "panoid", "")).strip()
        raw_id = str(getattr(row, "image_id", f"{source_name}_{idx}")).strip()
        sample_id = f"{source_name}_{raw_id}".replace("/", "_")
        subdiv = getattr(row, "subdivision", "") if has_subdiv else ""
        meta = {
            "id": sample_id,
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "country_iso2": countries[idx],
            "geocell_id": int(gids[idx]),
            "dlat": float(dlats[idx]),
            "dlon": float(dlons[idx]),
            "region": "" if pd.isna(subdiv) else str(subdiv),
            "panoid": panoid,
            "source": source_name,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        _add_bytes_to_tar(tar_out, f"{sample_id}.jpg", jpg)
        _add_bytes_to_tar(tar_out, f"{sample_id}.json", meta_bytes)
        if panoid:
            panoids.add(panoid)
        written += 1
    return written, panoids


def _list_repo_parquets(repo_id: str, prefix: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def _download_repo_parquet(repo_id: str, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )


def _sync_tar_and_cleanup(tar_path: Path, gcs_out: str | None) -> None:
    if gcs_out:
        rel_parent = tar_path.parent.name
        dest_prefix = gcs_out.rstrip("/") if rel_parent not in ("train", "oof") else f"{gcs_out.rstrip('/')}/{rel_parent}"
        upload_file(tar_path, dest_prefix)
        tar_path.unlink(missing_ok=True)


def pack_gsv_splits(
    geocells_path: Path,
    out_dir: Path,
    gcs_out: str | None = None,
    world_repo: str = WORLD_GSV_REPO,
    acw_repo: str = ACW_GSV_REPO,
    world_max_train: int = 600_000,
    acw_max_train: int = 600_000,
    oof_max: int = 100_000,
    num_train_shards: int = 100,
    num_oof_shards: int = 20,
    min_val_km: float = 1.0,
    seed: int = 42,
    max_wall_minutes: int = 0,
    mode: str = "standard",
    common_keep_prob: float = 0.4,
    weakness_weights: Path | None = None,
) -> dict:
    """Pack mixed `world-streetview-500k` + `streetview-acw-300k` shards with zero panoid/spatial leakage."""
    t0 = time.perf_counter()
    weakness_mode = mode == "weakness-targeted"
    extra_hard = mode == "extra-hard" or weakness_mode
    default_keep_prob, country_keep_probs = (
        load_weakness_weights(weakness_weights) if (weakness_mode and weakness_weights is not None) else (1.0, {})
    )
    if extra_hard:
        oof_max = 0
        num_oof_shards = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "train"
    oof_dir = out_dir / "oof"
    cache_dir = out_dir / "_hf_cache"
    train_dir.mkdir(parents=True, exist_ok=True)
    if num_oof_shards > 0:
        oof_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    table = load_geocell_table(geocells_path)
    assigner = GeocellAssigner(table)
    rng = np.random.default_rng(seed)

    # 1. Pack held-out validation splits first and build unified exclusion index.
    val_lats: list[np.ndarray] = []
    val_lons: list[np.ndarray] = []
    val_panoids: set[str] = set()
    val_counts: dict[str, int] = {}

    val_specs = [
        ("world_gsv", world_repo, out_dir / "world_gsv_val_3000.tar"),
        ("acw_gsv", acw_repo, out_dir / "acw_val_2998.tar"),
    ]
    for src_name, repo_id, tar_path in val_specs:
        val_files = _list_repo_parquets(repo_id, "data/val-")
        dfs = []
        for vf in val_files:
            p = _download_repo_parquet(repo_id, vf, cache_dir / src_name)
            dfs.append(_load_parquet_df(p))
            p.unlink(missing_ok=True)
        vdf = pd.concat(dfs, ignore_index=True)
        with tarfile.open(tar_path, "w") as tar_out:
            cnt, pset = _pack_rows_to_tar(vdf, tar_out, assigner, src_name)
        val_counts[src_name] = cnt
        val_panoids.update(pset)
        val_lats.append(vdf["latitude"].to_numpy(dtype=np.float64))
        val_lons.append(vdf["longitude"].to_numpy(dtype=np.float64))
        if extra_hard:
            tar_path.unlink(missing_ok=True)
        else:
            _sync_tar_and_cleanup(tar_path, gcs_out)
        print(f"Packed val {src_name}: {cnt} rows", flush=True)

    _, val_tree = build_val_exclusion_index(
        np.concatenate(val_lats), np.concatenate(val_lons), list(val_panoids)
    )

    # 2. Open train and OOF sharded tars.
    shard_prefix = "gsv_train_weak" if weakness_mode else ("gsv_train_hard" if extra_hard else "gsv_train")
    train_paths = [train_dir / f"{shard_prefix}_{i:02d}.tar" for i in range(num_train_shards)]
    oof_paths = [oof_dir / f"gsv_oof_{i:02d}.tar" for i in range(num_oof_shards)]
    train_tars = [tarfile.open(p, "w") for p in train_paths]
    oof_tars = [tarfile.open(p, "w") for p in oof_paths]

    train_panoids: set[str] = set()
    oof_panoids: set[str] = set()
    train_counts = {"world_gsv": 0, "acw_gsv": 0}
    oof_counts = {"world_gsv": 0, "acw_gsv": 0}
    dropped_panoid_total = 0
    dropped_spatial_total = 0
    min_val_km_verified = float("inf")
    train_rr = 0
    oof_rr = 0
    per_src_oof_cap = oof_max // 2

    train_specs = [
        ("world_gsv", world_repo, world_max_train, per_src_oof_cap),
        ("acw_gsv", acw_repo, acw_max_train, oof_max - per_src_oof_cap),
    ]
    try:
        for src_name, repo_id, t_cap, o_cap in train_specs:
            all_train_files = _list_repo_parquets(repo_id, "data/train-")
            # Sample ~150 evenly spaced shards in standard mode, or strictly unused shards in extra-hard mode.
            std_files = select_evenly_spaced_files(all_train_files, max_files=150)
            if extra_hard:
                std_set = set(std_files)
                chosen_files = [f for f in all_train_files if f not in std_set]
            else:
                chosen_files = std_files
            rng.shuffle(chosen_files)
            for shard_idx, tf in enumerate(chosen_files):
                if train_counts[src_name] >= t_cap and oof_counts[src_name] >= o_cap:
                    break
                if max_wall_minutes > 0 and (time.perf_counter() - t0) >= max_wall_minutes * 60.0:
                    print(f"Wall-time stop reached at {src_name} shard {shard_idx}", flush=True)
                    break
                p = _download_repo_parquet(repo_id, tf, cache_dir / src_name)
                raw_df = _load_parquet_df(p)
                p.unlink(missing_ok=True)
                clean_df, fstats = filter_non_leaking_rows(raw_df, val_panoids, val_tree, min_km=min_val_km)
                dropped_panoid_total += int(fstats["dropped_panoid"])
                dropped_spatial_total += int(fstats["dropped_spatial"])
                if np.isfinite(fstats["min_val_km"]):
                    min_val_km_verified = min(min_val_km_verified, float(fstats["min_val_km"]))
                if len(clean_df) == 0:
                    continue

                perm = rng.permutation(len(clean_df))
                clean_df = clean_df.iloc[perm].reset_index(drop=True)
                buckets = [assign_panoid_bucket(pid) for pid in clean_df["panoid"]]
                oof_mask = np.array([b == "oof" for b in buckets], dtype=bool)
                train_df = clean_df.loc[~oof_mask].reset_index(drop=True)
                if weakness_mode:
                    train_df = filter_weakness_targeted_rows(
                        train_df,
                        country_keep_probs=country_keep_probs,
                        default_keep_prob=default_keep_prob,
                        rng=rng,
                    )
                elif extra_hard:
                    train_df = filter_hard_priority_rows(train_df, common_keep_prob=common_keep_prob, rng=rng)
                oof_df = clean_df.loc[oof_mask].reset_index(drop=True)

                need_t = max(0, t_cap - train_counts[src_name])
                if need_t > 0 and len(train_df) > 0:
                    sub = train_df.iloc[:need_t]
                    chunks = np.array_split(np.arange(len(sub)), min(len(sub), num_train_shards))
                    for idxs in chunks:
                        cnt, pset = _pack_rows_to_tar(sub.iloc[idxs], train_tars[train_rr], assigner, src_name)
                        train_counts[src_name] += cnt
                        train_panoids.update(pset)
                        train_rr = (train_rr + 1) % num_train_shards

                need_o = max(0, o_cap - oof_counts[src_name])
                if need_o > 0 and len(oof_df) > 0:
                    sub = oof_df.iloc[:need_o]
                    chunks = np.array_split(np.arange(len(sub)), min(len(sub), num_oof_shards))
                    for idxs in chunks:
                        cnt, pset = _pack_rows_to_tar(sub.iloc[idxs], oof_tars[oof_rr], assigner, src_name)
                        oof_counts[src_name] += cnt
                        oof_panoids.update(pset)
                        oof_rr = (oof_rr + 1) % num_oof_shards

                if (shard_idx + 1) % 10 == 0:
                    print(
                        f"[{src_name}] {shard_idx + 1}/{len(chosen_files)} shards | "
                        f"train={train_counts[src_name]}/{t_cap} oof={oof_counts[src_name]}/{o_cap}",
                        flush=True,
                    )
    finally:
        for t in train_tars:
            t.close()
        for t in oof_tars:
            t.close()

    if gcs_out:
        upload_files_batch(train_paths, f"{gcs_out.rstrip('/')}/train", unlink=True)
        if oof_paths:
            upload_files_batch(oof_paths, f"{gcs_out.rstrip('/')}/oof", unlink=True)

    manifest = {
        "mode": mode,
        "common_keep_prob": common_keep_prob if extra_hard else 1.0,
        "world_repo": world_repo,
        "acw_repo": acw_repo,
        "geocells_path": str(geocells_path),
        "val_counts": val_counts,
        "train_counts": train_counts,
        "train_total": sum(train_counts.values()),
        "oof_counts": oof_counts,
        "oof_total": sum(oof_counts.values()),
        "unique_val_panoids": len(val_panoids),
        "unique_train_panoids": len(train_panoids),
        "unique_oof_panoids": len(oof_panoids),
        "panoid_overlap_train_val": len(train_panoids & val_panoids),
        "panoid_overlap_train_oof": len(train_panoids & oof_panoids),
        "panoid_overlap_oof_val": len(oof_panoids & val_panoids),
        "dropped_panoid_total": dropped_panoid_total,
        "dropped_spatial_total": dropped_spatial_total,
        "min_val_km_threshold": min_val_km,
        "min_val_km_verified": round(min_val_km_verified, 4) if np.isfinite(min_val_km_verified) else None,
        "num_train_shards": num_train_shards,
        "num_oof_shards": num_oof_shards,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_name = "gsv_weak_manifest.json" if weakness_mode else ("gsv_hard_manifest.json" if extra_hard else "gsv_manifest.json")
    manifest_path = out_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if gcs_out:
        upload_file(manifest_path, gcs_out.rstrip("/"))
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack anti-leakage mixed Google Street View WebDataset shards")
    p.add_argument("--geocells", type=Path, default=Path("data/splits/geocells_12k.parquet"))
    p.add_argument("--out-dir", type=Path, default=Path("data/shards_gsv"))
    p.add_argument("--gcs-out", default=None)
    p.add_argument("--world-max-train", type=int, default=600_000)
    p.add_argument("--acw-max-train", type=int, default=600_000)
    p.add_argument("--oof-max", type=int, default=100_000)
    p.add_argument("--num-train-shards", type=int, default=100)
    p.add_argument("--num-oof-shards", type=int, default=20)
    p.add_argument("--min-val-km", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-wall-minutes", type=int, default=0)
    p.add_argument("--mode", choices=("standard", "extra-hard", "weakness-targeted"), default="standard")
    p.add_argument("--common-keep-prob", type=float, default=0.4)
    p.add_argument("--weakness-weights", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = pack_gsv_splits(
        geocells_path=args.geocells,
        out_dir=args.out_dir,
        gcs_out=args.gcs_out,
        world_max_train=args.world_max_train,
        acw_max_train=args.acw_max_train,
        oof_max=args.oof_max,
        num_train_shards=args.num_train_shards,
        num_oof_shards=args.num_oof_shards,
        min_val_km=args.min_val_km,
        seed=args.seed,
        max_wall_minutes=args.max_wall_minutes,
        mode=args.mode,
        common_keep_prob=args.common_keep_prob,
        weakness_weights=args.weakness_weights,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
