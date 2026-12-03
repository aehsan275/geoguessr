import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import duckdb
from huggingface_hub import hf_hub_download, hf_hub_url
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common.geo import EARTH_RADIUS_KM, latlon_to_xyz, normalize_country_iso2
from data.build_geocells import assign_geocells, fit_geocells

WANTED_COLUMNS = ("id", "latitude", "longitude", "country", "region", "sub-region", "city")


def _prefer_ipv4() -> None:
    """Filter DNS results to IPv4 so stalled IPv6 CDN routes are skipped."""
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo


def _download_file(filename: str, raw_dir: Path) -> Path:
    dest = raw_dir / filename
    if dest.exists() and dest.stat().st_size > 0 and not (raw_dir / f"{filename}.part").exists():
        return dest
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        url = hf_hub_url(repo_id="osv5m/osv5m", filename=filename, repo_type="dataset")
        part = raw_dir / f"{filename}.part"
        subprocess.run(
            [curl_bin, "-4", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(part), url],
            check=True,
        )
        part.replace(dest)
        return dest
    _prefer_ipv4()
    return Path(hf_hub_download(repo_id="osv5m/osv5m", filename=filename, repo_type="dataset", local_dir=str(raw_dir)))


def download_metadata(raw_dir: Path = Path("data/raw")) -> tuple[Path, Path]:
    """Download OSV-5M train.csv and test.csv into `raw_dir`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    return _download_file("train.csv", raw_dir), _download_file("test.csv", raw_dir)


def load_osv5m_csv(csv_path: Path) -> pd.DataFrame:
    """Read required OSV-5M metadata columns via DuckDB with low memory overhead."""
    con = duckdb.connect()
    try:
        path_str = str(csv_path)
        schema = con.execute("DESCRIBE SELECT * FROM read_csv_auto(?, header=true)", [path_str]).fetchall()
        available = {row[0] for row in schema}
        cols = [c for c in WANTED_COLUMNS if c in available]
        if not {"id", "latitude", "longitude", "country"}.issubset(cols):
            raise ValueError(f"Missing required columns in {csv_path}: found {sorted(available)}")
        select_expr = ", ".join(f'CAST("{c}" AS VARCHAR) AS "{c}"' if c == "id" else f'"{c}"' for c in cols)
        return con.execute(f"SELECT {select_expr} FROM read_csv_auto(?, header=true)", [path_str]).df()
    finally:
        con.close()


def clean_metadata_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Filter invalid coordinates/IDs and attach canonical `country_iso2`."""
    out = df.copy()
    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    valid_geo = (
        out["id"].notna()
        & (out["id"].astype(str).str.strip() != "")
        & np.isfinite(out["latitude"])
        & np.isfinite(out["longitude"])
        & out["latitude"].between(-90.0, 90.0)
        & out["longitude"].between(-180.0, 180.0)
    )
    out = out.loc[valid_geo].copy()
    out["id"] = out["id"].astype(str).str.strip()

    unique_countries = out["country"].dropna().unique()
    country_map = {raw: normalize_country_iso2(str(raw)) for raw in unique_countries}
    out["country_iso2"] = out["country"].map(country_map)
    out = out.loc[out["country_iso2"].notna()].copy()
    return out.reset_index(drop=True)


def _allocate_tempered_counts(
    counts: dict[str, int],
    target_size: int,
    alpha: float,
    max_per_country: int,
) -> dict[str, int]:
    countries = sorted(counts)
    caps = {c: min(counts[c], max_per_country) for c in countries}
    goal = min(target_size, sum(caps.values()))
    alloc = {c: 0 for c in countries}
    remaining = goal

    while remaining > 0:
        free = [c for c in countries if alloc[c] < caps[c]]
        if not free:
            break
        weights = np.array([counts[c] ** alpha for c in free], dtype=np.float64)
        quotas = (weights / weights.sum()) * remaining
        added = np.minimum(np.floor(quotas).astype(int), [caps[c] - alloc[c] for c in free])
        for c, add in zip(free, added):
            alloc[c] += int(add)
            remaining -= int(add)
        if remaining == 0:
            break
        if added.sum() == 0:
            order = sorted(
                range(len(free)),
                key=lambda i: (-(quotas[i] - np.floor(quotas[i])), free[i]),
            )
            for idx in order[:remaining]:
                c = free[idx]
                alloc[c] += 1
                remaining -= 1
    return alloc


def stratified_sample_indices(
    df: pd.DataFrame,
    target_size: int,
    alpha: float,
    max_per_country: int,
    seed: int = 42,
) -> np.ndarray:
    """Draw deterministic temperature-tempered per-country sample positions."""
    counts = df["country_iso2"].value_counts().to_dict()
    alloc = _allocate_tempered_counts(counts, target_size=target_size, alpha=alpha, max_per_country=max_per_country)
    rng = np.random.default_rng(seed)

    chosen = []
    for country, grp_idx in df.groupby("country_iso2", sort=True).groups.items():
        q_c = alloc.get(country, 0)
        if q_c <= 0:
            continue
        pos = df.index.get_indexer(grp_idx)
        if q_c >= len(pos):
            chosen.append(pos)
        else:
            chosen.append(rng.choice(pos, size=q_c, replace=False))
    if not chosen:
        return np.empty(0, dtype=np.int64)
    all_pos = np.concatenate(chosen)
    all_pos.sort()
    return all_pos


def nearest_train_distance_km(
    train_lat: np.ndarray,
    train_lon: np.ndarray,
    eval_lat: np.ndarray,
    eval_lon: np.ndarray,
) -> np.ndarray:
    """Exact great-circle nearest-neighbor distance (km) from eval points to train."""
    tx, ty, tz = latlon_to_xyz(train_lat, train_lon)
    ex, ey, ez = latlon_to_xyz(eval_lat, eval_lon)
    tree = cKDTree(np.column_stack((tx, ty, tz)))
    chord, _ = tree.query(np.column_stack((ex, ey, ez)), workers=-1)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, chord * 0.5))


def _country_summary(df: pd.DataFrame) -> dict:
    vc = df["country_iso2"].value_counts()
    total = max(1, len(df))
    top10 = {c: {"count": int(n), "share": round(float(n) / total, 4)} for c, n in vc.head(10).items()}
    return {
        "rows": int(len(df)),
        "unique_countries": int(len(vc)),
        "max_country_share": round(float(vc.iloc[0]) / total, 4) if len(vc) else 0.0,
        "top10_countries": top10,
    }


def build_splits_from_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_size: int = 1_000_000,
    val_size: int = 200,
    test_size: int = 5000,
    frontier_size: int = 100,
    total_cells: int = 5000,
    min_cell_size: int = 50,
    min_sep_km: float = 1.0,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    """Clean splits, verify spatial separation, fit geocells, and assemble manifest."""
    clean_train = clean_metadata_frame(train_df)
    clean_test = clean_metadata_frame(test_df)

    train_ids = set(clean_train["id"])
    clean_test = clean_test.loc[~clean_test["id"].isin(train_ids)].reset_index(drop=True)

    nn_km = nearest_train_distance_km(
        clean_train["latitude"].to_numpy(dtype=np.float64),
        clean_train["longitude"].to_numpy(dtype=np.float64),
        clean_test["latitude"].to_numpy(dtype=np.float64),
        clean_test["longitude"].to_numpy(dtype=np.float64),
    )
    keep_mask = nn_km >= min_sep_km
    dropped_leakage = int((~keep_mask).sum())
    clean_test = clean_test.loc[keep_mask].reset_index(drop=True)
    kept_nn_km = nn_km[keep_mask]

    test_pos = stratified_sample_indices(clean_test, test_size, alpha=0.6, max_per_country=150, seed=seed)
    test_split = clean_test.iloc[test_pos].reset_index(drop=True)
    test_nn_km = kept_nn_km[test_pos]

    frontier_pos = stratified_sample_indices(test_split, frontier_size, alpha=0.5, max_per_country=3, seed=seed + 1)
    frontier_flag = np.zeros(len(test_split), dtype=bool)
    frontier_flag[frontier_pos] = True
    test_split["is_frontier_100"] = frontier_flag

    rem_mask = np.ones(len(clean_test), dtype=bool)
    rem_mask[test_pos] = False
    rem_test = clean_test.loc[rem_mask].reset_index(drop=True)
    rem_nn_km = kept_nn_km[rem_mask]

    val_pos = stratified_sample_indices(rem_test, val_size, alpha=0.6, max_per_country=8, seed=seed + 2)
    val_split = rem_test.iloc[val_pos].reset_index(drop=True)
    val_nn_km = rem_nn_km[val_pos]

    train_pos = stratified_sample_indices(clean_train, train_size, alpha=0.7, max_per_country=45_000, seed=seed)
    train_split = clean_train.iloc[train_pos].reset_index(drop=True)

    assert set(train_split["id"]).isdisjoint(test_split["id"])
    assert set(train_split["id"]).isdisjoint(val_split["id"])
    assert set(test_split["id"]).isdisjoint(val_split["id"])

    geocells_df = fit_geocells(clean_train, total_cells=total_cells, min_cell_size=min_cell_size, seed=seed)
    train_split = assign_geocells(train_split, geocells_df)
    val_split = assign_geocells(val_split, geocells_df)
    test_split = assign_geocells(test_split, geocells_df)

    eval_nn = np.concatenate([test_nn_km, val_nn_km])
    manifest = {
        "clean_train_rows": int(len(clean_train)),
        "clean_test_rows": int(len(clean_test)),
        "dropped_leakage_rows": dropped_leakage,
        "overlapping_ids": 0,
        "leakage_km": {
            "min": round(float(eval_nn.min()), 4) if len(eval_nn) else None,
            "p1": round(float(np.percentile(eval_nn, 1)), 4) if len(eval_nn) else None,
            "p5": round(float(np.percentile(eval_nn, 5)), 4) if len(eval_nn) else None,
            "median": round(float(np.median(eval_nn)), 4) if len(eval_nn) else None,
        },
        "splits": {
            "train_1m": _country_summary(train_split),
            "val_200": _country_summary(val_split),
            "test_5000": {**_country_summary(test_split), "frontier_100_rows": int(test_split["is_frontier_100"].sum())},
        },
        "geocells": {
            "count": int(len(geocells_df)),
            "unique_countries": int(geocells_df["country_iso2"].nunique()),
            "train_count_min": int(geocells_df["train_count"].min()),
            "train_count_median": float(geocells_df["train_count"].median()),
            "radius_p90_km_median": round(float(geocells_df["radius_p90_km"].median()), 2),
        },
    }
    splits = {"train_1m": train_split, "val_200": val_split, "test_5000": test_split}
    return splits, geocells_df, manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified OSV-5M splits and 5,000 geocells.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--download-only", action="store_true", help="Only fetch CSVs into raw_dir")
    parser.add_argument("--local-only", action="store_true", help="Read cached CSVs from raw_dir without network calls")
    args = parser.parse_args(argv)

    if args.local_only:
        train_path = args.raw_dir / "train.csv"
        test_path = args.raw_dir / "test.csv"
        if not (train_path.exists() and test_path.exists()):
            raise FileNotFoundError(f"Expected {train_path} and {test_path}; run without --local-only first")
    else:
        train_path, test_path = download_metadata(args.raw_dir)
        if args.download_only:
            print(f"Cached metadata:\n  train: {train_path}\n  test:  {test_path}")
            return

    train_raw = load_osv5m_csv(train_path)
    test_raw = load_osv5m_csv(test_path)
    splits, geocells_df, manifest = build_splits_from_frames(train_raw, test_raw)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "train_1m.parquet": splits["train_1m"],
        "val_200.parquet": splits["val_200"],
        "test_5000.parquet": splits["test_5000"],
        "geocells.parquet": geocells_df,
    }
    sha256s = {}
    for name, frame in artifacts.items():
        out_path = args.output_dir / name
        frame.to_parquet(out_path, index=False)
        sha256s[name] = _sha256_file(out_path)
    manifest["sha256"] = sha256s

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote splits, geocells, and manifest to {args.output_dir}")


if __name__ == "__main__":
    main()
