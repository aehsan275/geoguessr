import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import tarfile
import threading
import zipfile

import pandas as pd
from PIL import Image

from common.hf import download_hf_file
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from infra.gcs import list_names, upload_file

TEST_SHARD_COUNT = 5
TRAIN_SHARD_COUNT = 98


def load_split_lookup(parquet_path: Path) -> dict[str, dict]:
    """Load a Phase 0 split parquet into a JSON-ready lookup keyed by string `id`."""
    df = pd.read_parquet(parquet_path)
    has_region = "region" in df.columns
    lookup: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        img_id = str(row.id)
        reg = getattr(row, "region", "") if has_region else ""
        lookup[img_id] = {
            "id": img_id,
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "country_iso2": str(row.country_iso2),
            "geocell_id": int(row.geocell_id),
            "dlat": float(row.dlat),
            "dlon": float(row.dlon),
            "region": "" if pd.isna(reg) else str(reg),
        }
    return lookup


def is_valid_jpeg_bytes(raw: bytes) -> bool:
    """Return True iff `raw` is a non-corrupt JPEG payload."""
    if len(raw) < 4 or not raw.startswith(b"\xff\xd8\xff"):
        return False
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        return True
    except Exception:
        return False


def _add_bytes_to_tar(tar_out: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar_out.addfile(info, io.BytesIO(payload))


def _route_zip_entries(
    zip_path: Path,
    targets: dict[str, tuple[dict[str, dict], tarfile.TarFile, set[str]]],
) -> tuple[dict[str, int], int]:
    counts = {name: 0 for name in targets}
    skipped_corrupt = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for entry in zf.infolist():
            if entry.is_dir() or not entry.filename.lower().endswith((".jpg", ".jpeg")):
                continue
            img_id = Path(entry.filename).stem
            matched = [(name, tup) for name, tup in targets.items() if img_id in tup[0] and img_id not in tup[2]]
            if not matched:
                continue
            raw_jpg = zf.read(entry)
            if not is_valid_jpeg_bytes(raw_jpg):
                skipped_corrupt += 1
                continue
            for name, (lookup, tar_out, seen) in matched:
                meta_bytes = json.dumps(lookup[img_id], separators=(",", ":")).encode("utf-8")
                _add_bytes_to_tar(tar_out, f"{img_id}.jpg", raw_jpg)
                _add_bytes_to_tar(tar_out, f"{img_id}.json", meta_bytes)
                seen.add(img_id)
                counts[name] += 1
    return counts, skipped_corrupt


def extract_matching_from_zip(
    zip_path: Path,
    lookup: dict[str, dict],
    tar_out: tarfile.TarFile,
    seen_ids: set[str] | None = None,
) -> tuple[int, int]:
    """Copy matching `<id>.jpg` raw bytes and `<id>.json` metadata from `zip_path` into `tar_out`."""
    seen = seen_ids if seen_ids is not None else set()
    counts, skipped_corrupt = _route_zip_entries(zip_path, {"out": (lookup, tar_out, seen)})
    return counts["out"], skipped_corrupt


def pack_zips_to_tar(zip_paths: list[Path], lookup: dict[str, dict], out_tar: Path) -> dict:
    """Pack matching samples from `zip_paths` into `out_tar` atomically."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    part_tar = out_tar.with_name(f"{out_tar.name}.part")
    seen: set[str] = set()
    total_written = 0
    total_corrupt = 0

    with tarfile.open(part_tar, "w") as tar_out:
        for zip_path in zip_paths:
            w, c = extract_matching_from_zip(zip_path, lookup, tar_out, seen_ids=seen)
            total_written += w
            total_corrupt += c

    part_tar.replace(out_tar)
    return {"written": total_written, "skipped_corrupt": total_corrupt, "tar": str(out_tar)}


def download_osv5m_zip(split: str, shard_idx: int, work_dir: Path) -> Path:
    """Download `images/{split}/{shard_idx:02d}.zip` from `osv5m/osv5m` into `work_dir`."""
    return download_hf_file("osv5m/osv5m", f"images/{split}/{shard_idx:02d}.zip", work_dir / f"{split}_{shard_idx:02d}.zip")


def pack_eval_shards(
    splits_dir: Path,
    out_dir: Path,
    work_dir: Path,
    keep_zips: bool = False,
    num_test_zips: int = TEST_SHARD_COUNT,
) -> dict:
    """Stream OSV-5M test zips once into `val_200.tar` and `test_5000.tar`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_out, test_out = out_dir / "val_200.tar", out_dir / "test_5000.tar"
    if val_out.exists() and val_out.stat().st_size > 0 and test_out.exists() and test_out.stat().st_size > 0:
        manifest_path = out_dir / "eval_pack_manifest.json"
        if manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    val_lookup = load_split_lookup(splits_dir / "val_200.parquet")
    test_lookup = load_split_lookup(splits_dir / "test_5000.parquet")
    val_part = val_out.with_name("val_200.tar.part")
    test_part = test_out.with_name("test_5000.tar.part")
    val_seen: set[str] = set()
    test_seen: set[str] = set()
    corrupt_total = 0

    with tarfile.open(val_part, "w") as val_tar, tarfile.open(test_part, "w") as test_tar:
        targets = {
            "val_200": (val_lookup, val_tar, val_seen),
            "test_5000": (test_lookup, test_tar, test_seen),
        }
        for idx in range(num_test_zips):
            zp = download_osv5m_zip("test", idx, work_dir)
            _, corrupt = _route_zip_entries(zp, targets)
            corrupt_total += corrupt
            if not keep_zips and zp.exists():
                zp.unlink()

    val_part.replace(val_out)
    test_part.replace(test_out)
    manifest = {
        "val_200": {"expected": len(val_lookup), "written": len(val_seen), "tar": str(val_out)},
        "test_5000": {"expected": len(test_lookup), "written": len(test_seen), "tar": str(test_out)},
        "skipped_corrupt": corrupt_total,
    }
    (out_dir / "eval_pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _list_remote_shards(gcs_dir: str) -> set[str]:
    return list_names(gcs_dir)


def _upload_to_gcs(local_path: Path, gcs_dir: str) -> None:
    upload_file(local_path, gcs_dir)


def pack_train_shards(
    splits_dir: Path,
    out_dir: Path,
    work_dir: Path,
    start: int = 0,
    end: int = TRAIN_SHARD_COUNT,
    keep_zips: bool = False,
    workers: int = 1,
    gcs_out: str | None = None,
    delete_local_after_upload: bool = True,
    watchdog: BudgetWatchdog | None = None,
    split_name: str = "train_1m",
) -> dict:
    """Pack `split_name` images across OSV-5M train zip indices `[start, end)` resumably."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    train_lookup = load_split_lookup(splits_dir / f"{split_name}.parquet")
    remote_existing = _list_remote_shards(gcs_out) if gcs_out else set()
    shards: dict[str, dict] = {}
    written_total = 0
    corrupt_total = 0
    abort_event = threading.Event()

    def _process_one(idx: int) -> tuple[str, dict, int, int]:
        key = f"{idx:02d}"
        if abort_event.is_set():
            raise BudgetExceededError("Aborted due to prior worker budget stop")
        if watchdog is not None:
            try:
                watchdog.check_or_abort()
            except BudgetExceededError:
                abort_event.set()
                raise

        tar_name = f"{split_name}_{key}.tar"
        out_tar = out_dir / tar_name
        if tar_name in remote_existing:
            return key, {"status": "skipped_remote", "tar": f"{gcs_out.rstrip('/')}/{tar_name}"}, 0, 0
        if out_tar.exists() and out_tar.stat().st_size > 0:
            return key, {"status": "skipped_existing", "tar": str(out_tar)}, 0, 0

        zp = download_osv5m_zip("train", idx, work_dir)
        stats = pack_zips_to_tar([zp], train_lookup, out_tar)
        if not keep_zips and zp.exists():
            zp.unlink()
        if gcs_out:
            _upload_to_gcs(out_tar, gcs_out)
            if delete_local_after_upload and out_tar.exists():
                out_tar.unlink()
            stats["tar"] = f"{gcs_out.rstrip('/')}/{tar_name}"
        return key, {"status": "packed", **stats}, int(stats["written"]), int(stats["skipped_corrupt"])

    def _write_manifest(aborted: bool = False) -> dict:
        ordered_shards = {k: shards[k] for k in sorted(shards)}
        manifest = {
            "expected_total": len(train_lookup),
            "written_in_run": written_total,
            "skipped_corrupt": corrupt_total,
            "aborted_for_budget": aborted,
            "shards": ordered_shards,
        }
        manifest_name = "train_pack_manifest.json" if split_name == "train_1m" else f"{split_name}_pack_manifest.json"
        (out_dir / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    try:
        if workers <= 1:
            for idx in range(start, end):
                key, info, w, c = _process_one(idx)
                shards[key] = info
                written_total += w
                corrupt_total += c
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_process_one, idx): idx for idx in range(start, end)}
                for fut in as_completed(futures):
                    try:
                        key, info, w, c = fut.result()
                    except BudgetExceededError:
                        abort_event.set()
                        for pending in futures:
                            pending.cancel()
                        raise
                    shards[key] = info
                    written_total += w
                    corrupt_total += c
    except BudgetExceededError:
        _write_manifest(aborted=True)
        raise

    return _write_manifest(aborted=False)


def pack_dual_train_shards(
    splits_dir: Path,
    out_dir: Path,
    work_dir: Path,
    start: int = 0,
    end: int = TRAIN_SHARD_COUNT,
    keep_zips: bool = False,
    workers: int = 1,
    split_name: str = "train_extra_1m5",
    gcs_out: str | None = None,
    extra_split_name: str = "detective_oof",
    extra_gcs_out: str | None = None,
    oof_start: int = 8,
    oof_end: int = 28,
    delete_local_after_upload: bool = True,
    watchdog: BudgetWatchdog | None = None,
) -> dict:
    """Download each OSV-5M train zip once and pack both primary and secondary splits simultaneously."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    primary_lookup = load_split_lookup(splits_dir / f"{split_name}.parquet")
    extra_lookup = load_split_lookup(splits_dir / f"{extra_split_name}.parquet")
    remote_primary = _list_remote_shards(gcs_out) if gcs_out else set()
    remote_extra = _list_remote_shards(extra_gcs_out) if extra_gcs_out else set()

    shards: dict[str, dict] = {}
    written_primary = 0
    written_extra = 0
    corrupt_total = 0
    abort_event = threading.Event()

    def _process_one(idx: int) -> tuple[str, dict, int, int, int]:
        key = f"{idx:02d}"
        if abort_event.is_set():
            raise BudgetExceededError("Aborted due to prior worker budget stop")
        if watchdog is not None:
            try:
                watchdog.check_or_abort()
            except BudgetExceededError:
                abort_event.set()
                raise

        p_tar_name = f"{split_name}_{key}.tar"
        p_out_tar = out_dir / p_tar_name
        need_primary = not (
            (gcs_out and p_tar_name in remote_primary)
            or (not gcs_out and p_out_tar.exists() and p_out_tar.stat().st_size > 0)
        )

        e_tar_name = f"{extra_split_name}_{key}.tar"
        e_out_tar = out_dir / e_tar_name
        in_extra_range = oof_start <= idx < oof_end
        need_extra = in_extra_range and not (
            (extra_gcs_out and e_tar_name in remote_extra)
            or (not extra_gcs_out and e_out_tar.exists() and e_out_tar.stat().st_size > 0)
        )

        if not need_primary and not need_extra:
            return key, {"status": "skipped_existing", "in_extra_range": in_extra_range}, 0, 0, 0

        zp = download_osv5m_zip("train", idx, work_dir)
        targets: dict[str, tuple[dict[str, dict], tarfile.TarFile, set[str]]] = {}
        open_tars: list[tuple[str, tarfile.TarFile, Path, Path, str | None]] = []
        try:
            if need_primary:
                p_part = p_out_tar.with_name(f"{p_out_tar.name}.part")
                p_tf = tarfile.open(p_part, "w")
                targets["primary"] = (primary_lookup, p_tf, set())
                open_tars.append(("primary", p_tf, p_part, p_out_tar, gcs_out))
            if need_extra:
                e_part = e_out_tar.with_name(f"{e_out_tar.name}.part")
                e_tf = tarfile.open(e_part, "w")
                targets["extra"] = (extra_lookup, e_tf, set())
                open_tars.append(("extra", e_tf, e_part, e_out_tar, extra_gcs_out))

            counts, corrupt = _route_zip_entries(zp, targets)
        finally:
            for _, tf_handle, _, _, _ in open_tars:
                tf_handle.close()
            if not keep_zips and zp.exists():
                zp.unlink()

        for _, _, part_path, final_path, target_gcs in open_tars:
            part_path.replace(final_path)
            if target_gcs:
                _upload_to_gcs(final_path, target_gcs)
                if delete_local_after_upload and final_path.exists():
                    final_path.unlink()

        wp = counts.get("primary", 0)
        we = counts.get("extra", 0)
        info = {
            "status": "packed",
            "primary_written": wp,
            "extra_written": we,
            "skipped_corrupt": corrupt,
        }
        return key, info, wp, we, corrupt

    def _write_manifest(aborted: bool = False) -> dict:
        ordered_shards = {k: shards[k] for k in sorted(shards)}
        manifest = {
            "split_name": split_name,
            "extra_split_name": extra_split_name,
            "written_primary": written_primary,
            "written_extra": written_extra,
            "skipped_corrupt": corrupt_total,
            "aborted_for_budget": aborted,
            "shards": ordered_shards,
        }
        (out_dir / f"{split_name}_dual_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    try:
        if workers <= 1:
            for idx in range(start, end):
                key, info, wp, we, c = _process_one(idx)
                shards[key] = info
                written_primary += wp
                written_extra += we
                corrupt_total += c
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_process_one, idx): idx for idx in range(start, end)}
                for fut in as_completed(futures):
                    try:
                        key, info, wp, we, c = fut.result()
                    except BudgetExceededError:
                        abort_event.set()
                        for pending in futures:
                            pending.cancel()
                        raise
                    shards[key] = info
                    written_primary += wp
                    written_extra += we
                    corrupt_total += c
    except BudgetExceededError:
        _write_manifest(aborted=True)
        raise

    return _write_manifest(aborted=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pack OSV-5M split images into native-resolution WebDataset tars.")
    parser.add_argument("--mode", choices=("eval", "train", "dual", "all"), default="eval")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--work-dir", type=Path, default=Path("data/raw/zips"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=TRAIN_SHARD_COUNT)
    parser.add_argument("--keep-zips", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--keep-local", action="store_true")
    parser.add_argument("--split-name", default="train_1m")
    parser.add_argument("--extra-split-name", default="detective_oof")
    parser.add_argument("--extra-gcs-out", default=None)
    parser.add_argument("--oof-start", type=int, default=8)
    parser.add_argument("--oof-end", type=int, default=28)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=None)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=0.09)
    args = parser.parse_args(argv)

    if args.mode in ("eval", "all"):
        res = pack_eval_shards(args.splits_dir, args.out_dir, args.work_dir, keep_zips=args.keep_zips)
        print(f"Eval shards packed: {res}")
    if args.mode in ("train", "all"):
        watchdog = BudgetWatchdog(
            hourly_usd=args.hourly_usd,
            prior_spend_cad=args.prior_spend_cad,
            hard_cap_cad=args.hard_cap_cad,
            run_cap_cad=args.run_cap_cad,
        )
        try:
            res = pack_train_shards(
                args.splits_dir,
                args.out_dir,
                args.work_dir,
                start=args.start,
                end=args.end,
                keep_zips=args.keep_zips,
                workers=args.workers,
                gcs_out=args.gcs_out,
                delete_local_after_upload=not args.keep_local,
                watchdog=watchdog,
                split_name=args.split_name,
            )
        except BudgetExceededError as exc:
            print(f"ABORTED PACKING: {exc}")
            raise SystemExit(42)
        print(f"Train shards packed: written_in_run={res['written_in_run']}")
    if args.mode == "dual":
        watchdog = BudgetWatchdog(
            hourly_usd=args.hourly_usd,
            prior_spend_cad=args.prior_spend_cad,
            hard_cap_cad=args.hard_cap_cad,
            run_cap_cad=args.run_cap_cad,
        )
        try:
            res = pack_dual_train_shards(
                args.splits_dir,
                args.out_dir,
                args.work_dir,
                start=args.start,
                end=args.end,
                keep_zips=args.keep_zips,
                workers=args.workers,
                split_name=args.split_name,
                gcs_out=args.gcs_out,
                extra_split_name=args.extra_split_name,
                extra_gcs_out=args.extra_gcs_out,
                oof_start=args.oof_start,
                oof_end=args.oof_end,
                delete_local_after_upload=not args.keep_local,
                watchdog=watchdog,
            )
        except BudgetExceededError as exc:
            print(f"ABORTED DUAL PACKING: {exc}")
            raise SystemExit(42)
        print(f"Dual shards packed: primary={res['written_primary']} extra={res['written_extra']}")


if __name__ == "__main__":
    main()
