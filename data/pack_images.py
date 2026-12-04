import io
import json
from pathlib import Path
import tarfile
import zipfile

import pandas as pd
from PIL import Image

METADATA_FIELDS = ("id", "latitude", "longitude", "country_iso2", "geocell_id", "dlat", "dlon", "region")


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


def extract_matching_from_zip(
    zip_path: Path,
    lookup: dict[str, dict],
    tar_out: tarfile.TarFile,
    seen_ids: set[str] | None = None,
) -> tuple[int, int]:
    """Copy matching `<id>.jpg` raw bytes and `<id>.json` metadata from `zip_path` into `tar_out`."""
    written = 0
    skipped_corrupt = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for entry in zf.infolist():
            if entry.is_dir() or not entry.filename.lower().endswith((".jpg", ".jpeg")):
                continue
            img_id = Path(entry.filename).stem
            meta = lookup.get(img_id)
            if meta is None:
                continue
            if seen_ids is not None and img_id in seen_ids:
                continue
            raw_jpg = zf.read(entry)
            if not is_valid_jpeg_bytes(raw_jpg):
                skipped_corrupt += 1
                continue
            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            _add_bytes_to_tar(tar_out, f"{img_id}.jpg", raw_jpg)
            _add_bytes_to_tar(tar_out, f"{img_id}.json", meta_bytes)
            if seen_ids is not None:
                seen_ids.add(img_id)
            written += 1
    return written, skipped_corrupt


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
