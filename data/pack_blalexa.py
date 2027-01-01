import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image

from data.pack_gsv import (
    ACW_GSV_REPO,
    WORLD_GSV_REPO,
    _download_repo_parquet,
    _list_repo_parquets,
    _load_parquet_df,
    build_val_exclusion_index,
    extract_jpeg_bytes,
    filter_non_leaking_rows,
)
from data.pack_images import _add_bytes_to_tar
from infra.gcs import upload_file, upload_files_batch
from instinct.geo_targets import GeocellAssigner, load_geocell_table

BLALEXA_REPO = "blalexa/google-streetview-panoramas-geotagged"

_ISO3_FALLBACKS = {
    "XKX": "XK",
    "PSE": "PS",
    "TWN": "TW",
    "KOR": "KR",
    "PRK": "KP",
    "RUS": "RU",
    "VNM": "VN",
    "BOL": "BO",
    "TZA": "TZ",
    "IRN": "IR",
    "SYR": "SY",
    "VEN": "VE",
    "CZE": "CZ",
    "TUR": "TR",
    "LAO": "LA",
    "COD": "CD",
    "COG": "CG",
    "CIV": "CI",
    "BRN": "BN",
    "MAC": "MO",
    "HKG": "HK",
    "CUW": "CW",
    "IMN": "IM",
    "JEY": "JE",
    "GGY": "GG",
    "FRO": "FO",
    "REU": "RE",
    "GUM": "GU",
    "PRI": "PR",
    "VIR": "VI",
    "ASM": "AS",
    "MNP": "MP",
    "GLP": "GP",
    "MTQ": "MQ",
    "SPM": "PM",
    "GIB": "GI",
    "AND": "AD",
    "MCO": "MC",
    "SMR": "SM",
    "VAT": "VA",
    "LIE": "LI",
}
_ISO3_CACHE: dict[str, str] = {}


def iso3_to_iso2(iso3: str, country_name: str = "") -> str:
    """Convert an ISO-3166 alpha-3 code (with optional country name fallback) to alpha-2."""
    code = (iso3 or "").strip().upper()
    if code in _ISO3_CACHE:
        return _ISO3_CACHE[code]
    if code in _ISO3_FALLBACKS:
        _ISO3_CACHE[code] = _ISO3_FALLBACKS[code]
        return _ISO3_CACHE[code]
    result = ""
    try:
        import pycountry

        if len(code) == 3:
            rec = pycountry.countries.get(alpha_3=code)
            if rec is not None:
                result = rec.alpha_2
        if not result and country_name:
            name = str(country_name).strip()
            rec = pycountry.countries.get(name=name) or pycountry.countries.get(common_name=name)
            if rec is not None:
                result = rec.alpha_2
    except Exception:
        pass
    out = (result or code[:2]).upper()
    if code:
        _ISO3_CACHE[code] = out
    return out


def assign_blalexa_bucket(
    panoid: str,
    val_mod: int = 1000,
    val_thresh: int = 25,
    oof_thresh: int = 125,
) -> str:
    """Deterministically map `panoid` to `'val'`, `'oof'`, or `'train'` (all headings stay together)."""
    digest = hashlib.sha256(str(panoid).strip().encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % int(val_mod)
    if bucket < int(val_thresh):
        return "val"
    if bucket < int(oof_thresh):
        return "oof"
    return "train"


@lru_cache(maxsize=32)
def _build_erp_map(
    in_w: int,
    in_h: int,
    out_w: int,
    out_h: int,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float,
):
    fov_rad = math.radians(float(fov_deg))
    yaw_rad = math.radians(float(yaw_deg))
    pitch_rad = math.radians(float(pitch_deg))
    f = (out_w * 0.5) / math.tan(fov_rad * 0.5)

    xs = (np.arange(out_w, dtype=np.float32) + 0.5) - (out_w * 0.5)
    ys = (out_h * 0.5) - (np.arange(out_h, dtype=np.float32) + 0.5)
    rx, ry = np.meshgrid(xs, ys)
    rz = np.full_like(rx, f)

    cp = math.cos(pitch_rad)
    sp = math.sin(pitch_rad)
    ry_p = ry * cp + rz * sp
    rz_p = -ry * sp + rz * cp

    lon = np.arctan2(rx, rz_p) + yaw_rad
    hyp = np.sqrt(rx * rx + rz_p * rz_p)
    lat = np.arctan2(ry_p, hyp)

    u = ((lon / (2.0 * math.pi) + 0.5) * in_w) % in_w
    v = np.clip((0.5 - lat / math.pi) * (in_h - 1), 0.0, in_h - 1.0)

    u0 = np.floor(u).astype(np.int32) % in_w
    u1 = (u0 + 1) % in_w
    v0 = np.floor(v).astype(np.int32)
    v1 = np.minimum(v0 + 1, in_h - 1)
    du = (u - np.floor(u)).astype(np.float32)[..., None]
    dv = (v - v0).astype(np.float32)[..., None]
    return u0, u1, v0, v1, du, dv


def erp_to_rectilinear(
    erp_img: Image.Image,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    fov_deg: float = 90.0,
    out_w: int = 1024,
    out_h: int = 1024,
) -> Image.Image:
    """Project an equirectangular 360° panorama to a rectilinear NMPZ crop via cached bilinear remap."""
    arr = np.asarray(erp_img.convert("RGB"))
    in_h, in_w = arr.shape[:2]
    u0, u1, v0, v1, du, dv = _build_erp_map(in_w, in_h, out_w, out_h, float(yaw_deg), float(pitch_deg), float(fov_deg))

    c00 = arr[v0, u0].astype(np.float32)
    c10 = arr[v0, u1].astype(np.float32)
    c01 = arr[v1, u0].astype(np.float32)
    c11 = arr[v1, u1].astype(np.float32)
    top = c00 * (1.0 - du) + c10 * du
    bot = c01 * (1.0 - du) + c11 * du
    out = np.clip(top * (1.0 - dv) + bot * dv, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _headings_for_count(num_headings: int) -> list[int]:
    n = max(1, int(num_headings))
    return [int(round(i * 360.0 / n)) % 360 for i in range(n)]


def _normalize_blalexa_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["panoid"] = df["pano_id"].astype(str).str.strip()
    out["latitude"] = df["lat"].astype(np.float64)
    out["longitude"] = df["lon"].astype(np.float64)
    iso3_col = df["iso_a3"] if "iso_a3" in df.columns else [""] * len(df)
    ctry_col = df["country"] if "country" in df.columns else [""] * len(df)
    out["country_code"] = [
        iso3_to_iso2(str(a3) if pd.notna(a3) else "", str(cn) if pd.notna(cn) else "")
        for a3, cn in zip(iso3_col, ctry_col)
    ]
    out["date"] = df["date"].astype(str) if "date" in df.columns else ""
    out["image"] = df["image"]
    return out


def _load_existing_val_exclusion(
    cache_dir: Path,
    extra_val_tars: list[Path] | None = None,
    load_hf_gsv_vals: bool = True,
) -> tuple[set[str], list[np.ndarray], list[np.ndarray]]:
    val_panoids: set[str] = set()
    val_lats: list[np.ndarray] = []
    val_lons: list[np.ndarray] = []

    for tar_path in extra_val_tars or []:
        if not tar_path.exists():
            continue
        lats, lons = [], []
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                meta = json.loads(f.read().decode("utf-8"))
                pid = str(meta.get("panoid", "")).strip()
                if pid:
                    val_panoids.add(pid)
                lats.append(float(meta["latitude"]))
                lons.append(float(meta["longitude"]))
        if lats:
            val_lats.append(np.asarray(lats, dtype=np.float64))
            val_lons.append(np.asarray(lons, dtype=np.float64))

    if load_hf_gsv_vals:
        for src_name, repo_id in (("world_gsv", WORLD_GSV_REPO), ("acw_gsv", ACW_GSV_REPO)):
            val_files = _list_repo_parquets(repo_id, "data/val-")
            for vf in val_files:
                p = _download_repo_parquet(repo_id, vf, cache_dir / src_name)
                vdf = _load_parquet_df(p)
                p.unlink(missing_ok=True)
                if "panoid" in vdf.columns:
                    val_panoids.update(str(x).strip() for x in vdf["panoid"].dropna() if str(x).strip())
                val_lats.append(vdf["latitude"].to_numpy(dtype=np.float64))
                val_lons.append(vdf["longitude"].to_numpy(dtype=np.float64))
    return val_panoids, val_lats, val_lons


def _encode_jpeg(img: Image.Image, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


def _project_pano_worker(args: tuple[bytes, list[int], float, int, int]) -> list[tuple[int, bytes]]:
    jpg_in, yaw_list, fov_deg, out_size, jpeg_quality = args
    try:
        with Image.open(io.BytesIO(jpg_in)) as erp:
            if erp.width < 512 or erp.height < 256:
                return []
            erp_rgb = erp.convert("RGB")
            results: list[tuple[int, bytes]] = []
            for yaw in yaw_list:
                rect = erp_to_rectilinear(
                    erp_rgb,
                    yaw_deg=float(yaw),
                    pitch_deg=0.0,
                    fov_deg=fov_deg,
                    out_w=out_size,
                    out_h=out_size,
                )
                results.append((int(yaw), _encode_jpeg(rect, quality=jpeg_quality)))
            return results
    except Exception:
        return []


def pack_blalexa_splits(
    geocells_path: Path,
    out_dir: Path,
    gcs_out: str | None = None,
    repo_id: str = BLALEXA_REPO,
    headings: int = 4,
    out_size: int = 1024,
    fov_deg: float = 90.0,
    jpeg_quality: int = 88,
    val_max_panos: int = 750,
    oof_max_panos: int = 10_000,
    train_max_panos: int = 100_000,
    num_train_shards: int = 100,
    num_oof_shards: int = 20,
    min_val_km: float = 1.0,
    max_shards: int = 0,
    max_wall_minutes: int = 0,
    seed: int = 42,
    workers: int = 0,
    extra_val_tars: list[Path] | None = None,
    load_hf_gsv_vals: bool = True,
) -> dict:
    """Download `blalexa` 360° panos, project rectilinear views, and write leak-free WebDataset tars."""
    t0 = time.perf_counter()
    num_workers = max(1, int(workers) if int(workers) > 0 else (os.cpu_count() or 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir = out_dir / "train"
    oof_dir = out_dir / "oof"
    cache_dir = out_dir / "_hf_cache"
    train_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    table = load_geocell_table(geocells_path)
    assigner = GeocellAssigner(table)
    rng = np.random.default_rng(seed)
    yaw_list = _headings_for_count(headings)

    ext_panoids, ext_lats, ext_lons = _load_existing_val_exclusion(
        cache_dir=cache_dir,
        extra_val_tars=extra_val_tars,
        load_hf_gsv_vals=load_hf_gsv_vals,
    )
    all_val_panoids = set(ext_panoids)
    all_val_lats = np.concatenate(ext_lats) if ext_lats else np.empty(0, dtype=np.float64)
    all_val_lons = np.concatenate(ext_lons) if ext_lons else np.empty(0, dtype=np.float64)
    _, ext_val_tree = build_val_exclusion_index(all_val_lats, all_val_lons, list(all_val_panoids))

    parquet_files = _list_repo_parquets(repo_id, "data/")
    if not parquet_files:
        parquet_files = _list_repo_parquets(repo_id, "")
    rng.shuffle(parquet_files)
    if max_shards > 0:
        parquet_files = parquet_files[:max_shards]

    # Pre-scan strategy: hold out blalexa val panoids first, then filter train/oof against all val sets.
    # For single-pass streaming efficiency, track blalexa_val coordinates as encountered and rebuild
    # the tree when new val panoids are added; also run exact post-check reporting.
    blalexa_val_tar_path = out_dir / f"blalexa_val_{val_max_panos * len(yaw_list)}.tar"
    val_tar = tarfile.open(blalexa_val_tar_path, "w")
    train_paths = [train_dir / f"blalexa_train_{i:02d}.tar" for i in range(num_train_shards)]
    oof_paths = [oof_dir / f"blalexa_oof_{i:02d}.tar" for i in range(num_oof_shards)]
    train_tars = [tarfile.open(p, "w") for p in train_paths]
    oof_tars = [tarfile.open(p, "w") for p in oof_paths]

    val_panos = 0
    oof_panos = 0
    train_panos = 0
    val_frames = 0
    oof_frames = 0
    train_frames = 0
    dropped_panoid_total = 0
    dropped_spatial_total = 0
    min_val_km_verified = float("inf")
    train_panoids_set: set[str] = set()
    oof_panoids_set: set[str] = set()
    blalexa_val_panoids_set: set[str] = set()
    train_rr = 0
    oof_rr = 0

    def _write_projected_views(
        tar_obj: tarfile.TarFile,
        views: list[tuple[int, bytes]],
        meta_base: dict,
    ) -> int:
        written_local = 0
        for yaw, jpg_out in views:
            sid = f"{meta_base['id']}_h{yaw}"
            meta = dict(meta_base)
            meta["id"] = sid
            meta["heading_deg"] = int(yaw)
            _add_bytes_to_tar(tar_obj, f"{sid}.jpg", jpg_out)
            _add_bytes_to_tar(tar_obj, f"{sid}.json", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
            written_local += 1
        return written_local

    pool = ProcessPoolExecutor(max_workers=num_workers) if num_workers > 1 else None
    try:
        for shard_idx, pf in enumerate(parquet_files):
            if val_panos >= val_max_panos and oof_panos >= oof_max_panos and train_panos >= train_max_panos:
                break
            if max_wall_minutes > 0 and (time.perf_counter() - t0) >= max_wall_minutes * 60.0:
                print(f"Wall-time stop reached at shard {shard_idx}/{len(parquet_files)}", flush=True)
                break

            p = _download_repo_parquet(repo_id, pf, cache_dir / "blalexa")
            raw_df = _load_parquet_df(p)
            p.unlink(missing_ok=True)
            norm_df = _normalize_blalexa_df(raw_df)
            if len(norm_df) == 0:
                continue

            clean_df, fstats = filter_non_leaking_rows(norm_df, all_val_panoids, ext_val_tree, min_km=min_val_km)
            dropped_panoid_total += int(fstats["dropped_panoid"])
            dropped_spatial_total += int(fstats["dropped_spatial"])
            if np.isfinite(fstats["min_val_km"]):
                min_val_km_verified = min(min_val_km_verified, float(fstats["min_val_km"]))
            if len(clean_df) == 0:
                continue

            gids, dlats, dlons = assigner.assign_batch(
                clean_df["latitude"].to_numpy(dtype=np.float64),
                clean_df["longitude"].to_numpy(dtype=np.float64),
                clean_df["country_code"].tolist(),
            )
            perm = rng.permutation(len(clean_df))
            pending: list[tuple[str, str, dict, tuple[bytes, list[int], float, int, int]]] = []
            rem_val = max(0, val_max_panos - val_panos)
            rem_oof = max(0, oof_max_panos - oof_panos)
            rem_train = max(0, train_max_panos - train_panos)

            for i in perm:
                row = clean_df.iloc[int(i)]
                pid = str(row["panoid"]).strip()
                if not pid:
                    continue
                bucket = assign_blalexa_bucket(pid)
                if bucket == "val" and rem_val <= 0:
                    continue
                if bucket == "oof" and rem_oof <= 0:
                    continue
                if bucket == "train" and rem_train <= 0:
                    continue
                jpg_in = extract_jpeg_bytes(row["image"])
                if jpg_in is None:
                    continue
                meta_base = {
                    "id": f"blalexa_{pid}".replace("/", "_"),
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "country_iso2": str(row["country_code"]),
                    "geocell_id": int(gids[int(i)]),
                    "dlat": float(dlats[int(i)]),
                    "dlon": float(dlons[int(i)]),
                    "region": "",
                    "panoid": pid,
                    "date": str(row["date"]),
                    "source": "blalexa_gsv",
                }
                pending.append((bucket, pid, meta_base, (jpg_in, yaw_list, fov_deg, out_size, jpeg_quality)))
                if bucket == "val":
                    rem_val -= 1
                elif bucket == "oof":
                    rem_oof -= 1
                else:
                    rem_train -= 1

            if not pending:
                continue
            worker_args = [item[3] for item in pending]
            if pool is not None:
                projected_list = list(pool.map(_project_pano_worker, worker_args, chunksize=4))
            else:
                projected_list = [_project_pano_worker(wa) for wa in worker_args]

            added_val = False
            for (bucket, pid, meta_base, _), views in zip(pending, projected_list):
                if not views:
                    continue
                if bucket == "val":
                    cnt = _write_projected_views(val_tar, views, meta_base)
                    val_panos += 1
                    val_frames += cnt
                    blalexa_val_panoids_set.add(pid)
                    all_val_panoids.add(pid)
                    all_val_lats = np.append(all_val_lats, meta_base["latitude"])
                    all_val_lons = np.append(all_val_lons, meta_base["longitude"])
                    added_val = True
                elif bucket == "oof":
                    cnt = _write_projected_views(oof_tars[oof_rr], views, meta_base)
                    oof_panos += 1
                    oof_frames += cnt
                    oof_panoids_set.add(pid)
                    oof_rr = (oof_rr + 1) % num_oof_shards
                else:
                    cnt = _write_projected_views(train_tars[train_rr], views, meta_base)
                    train_panos += 1
                    train_frames += cnt
                    train_panoids_set.add(pid)
                    train_rr = (train_rr + 1) % num_train_shards

            if added_val:
                _, ext_val_tree = build_val_exclusion_index(all_val_lats, all_val_lons, list(all_val_panoids))

            if (shard_idx + 1) % 5 == 0 or shard_idx == 0:
                print(
                    f"[blalexa] {shard_idx + 1}/{len(parquet_files)} shards | "
                    f"val={val_panos}/{val_max_panos} oof={oof_panos}/{oof_max_panos} "
                    f"train={train_panos}/{train_max_panos} workers={num_workers} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        val_tar.close()
        for t in train_tars:
            t.close()
        for t in oof_tars:
            t.close()

    if gcs_out:
        prefix = gcs_out.rstrip("/")
        upload_file(blalexa_val_tar_path, prefix)
        upload_files_batch([p for p in train_paths if p.exists() and p.stat().st_size > 0], f"{prefix}/train", unlink=True)
        upload_files_batch([p for p in oof_paths if p.exists() and p.stat().st_size > 0], f"{prefix}/oof", unlink=True)

    manifest = {
        "repo_id": repo_id,
        "geocells_path": str(geocells_path),
        "out_size": int(out_size),
        "fov_deg": float(fov_deg),
        "headings": yaw_list,
        "jpeg_quality": int(jpeg_quality),
        "val_panos": val_panos,
        "val_frames": val_frames,
        "oof_panos": oof_panos,
        "oof_frames": oof_frames,
        "train_panos": train_panos,
        "train_frames": train_frames,
        "panoid_overlap_train_val": len(train_panoids_set & (blalexa_val_panoids_set | ext_panoids)),
        "panoid_overlap_train_oof": len(train_panoids_set & oof_panoids_set),
        "panoid_overlap_oof_val": len(oof_panoids_set & (blalexa_val_panoids_set | ext_panoids)),
        "dropped_panoid_total": dropped_panoid_total,
        "dropped_spatial_total": dropped_spatial_total,
        "min_val_km_threshold": float(min_val_km),
        "min_val_km_verified": round(min_val_km_verified, 4) if np.isfinite(min_val_km_verified) else None,
        "num_train_shards": num_train_shards,
        "num_oof_shards": num_oof_shards,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_path = out_dir / "blalexa_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if gcs_out:
        upload_file(manifest_path, gcs_out.rstrip("/"))
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack high-res blalexa 360° GSV panos into rectilinear NMPZ WebDataset tars.")
    p.add_argument("--geocells", type=Path, default=Path("data/splits/geocells_12k.parquet"))
    p.add_argument("--out-dir", type=Path, default=Path("data/shards_blalexa_1024"))
    p.add_argument("--gcs-out", default=None)
    p.add_argument("--headings", type=int, default=4)
    p.add_argument("--out-size", type=int, default=1024)
    p.add_argument("--fov", type=float, default=90.0)
    p.add_argument("--jpeg-quality", type=int, default=88)
    p.add_argument("--val-max-panos", type=int, default=750)
    p.add_argument("--oof-max-panos", type=int, default=10_000)
    p.add_argument("--train-max-panos", type=int, default=100_000)
    p.add_argument("--num-train-shards", type=int, default=100)
    p.add_argument("--num-oof-shards", type=int, default=20)
    p.add_argument("--min-val-km", type=float, default=1.0)
    p.add_argument("--max-shards", type=int, default=0)
    p.add_argument("--max-wall-minutes", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--skip-hf-gsv-vals", action="store_true")
    p.add_argument("--extra-val-tar", type=Path, action="append", default=[])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = pack_blalexa_splits(
        geocells_path=args.geocells,
        out_dir=args.out_dir,
        gcs_out=args.gcs_out,
        headings=args.headings,
        out_size=args.out_size,
        fov_deg=args.fov,
        jpeg_quality=args.jpeg_quality,
        val_max_panos=args.val_max_panos,
        oof_max_panos=args.oof_max_panos,
        train_max_panos=args.train_max_panos,
        num_train_shards=args.num_train_shards,
        num_oof_shards=args.num_oof_shards,
        min_val_km=args.min_val_km,
        max_shards=args.max_shards,
        max_wall_minutes=args.max_wall_minutes,
        seed=args.seed,
        workers=args.workers,
        extra_val_tars=args.extra_val_tar,
        load_hf_gsv_vals=not args.skip_hf_gsv_vals,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
