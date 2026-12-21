import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common.geo import EARTH_RADIUS_KM, latlon_to_xyz, normalize_country_iso2
from common.hf import download_hf_file
from data.build_geocells import allocate_tempered_budget, assign_geocells, fit_geocells

WANTED_COLUMNS = ("id", "latitude", "longitude", "country", "region", "sub-region", "city")


def download_metadata(raw_dir: Path = Path("data/raw")) -> tuple[Path, Path]:
    """Download OSV-5M train.csv and test.csv into `raw_dir`."""
    return (
        download_hf_file("osv5m/osv5m", "train.csv", raw_dir / "train.csv"),
        download_hf_file("osv5m/osv5m", "test.csv", raw_dir / "test.csv"),
    )


def load_osv5m_csv(csv_path: Path) -> pd.DataFrame:
    """Read required OSV-5M metadata columns via DuckDB."""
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

    country_map = {raw: normalize_country_iso2(str(raw)) for raw in out["country"].dropna().unique()}
    out["country_iso2"] = out["country"].map(country_map)
    return out.loc[out["country_iso2"].notna()].reset_index(drop=True)


def stratified_sample_indices(
    df: pd.DataFrame,
    target_size: int,
    alpha: float,
    max_per_country: int,
    seed: int = 42,
) -> np.ndarray:
    """Draw deterministic temperature-tempered per-country sample positions."""
    counts = df["country_iso2"].value_counts().to_dict()
    caps = {c: min(n, max_per_country) for c, n in counts.items()}
    alloc = allocate_tempered_budget(counts, caps, target_size, alpha)
    rng = np.random.default_rng(seed)

    chosen = []
    for country, grp_idx in df.groupby("country_iso2", sort=True).groups.items():
        q_c = alloc.get(country, 0)
        if q_c <= 0:
            continue
        pos = df.index.get_indexer(grp_idx)
        chosen.append(pos if q_c >= len(pos) else rng.choice(pos, size=q_c, replace=False))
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
    tree = cKDTree(np.column_stack(latlon_to_xyz(train_lat, train_lon)))
    chord, _ = tree.query(np.column_stack(latlon_to_xyz(eval_lat, eval_lon)), workers=-1)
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
    clean_test = clean_test.loc[~clean_test["id"].isin(set(clean_train["id"]))].reset_index(drop=True)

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
    splits = {
        "train_1m": assign_geocells(train_split, geocells_df),
        "val_200": assign_geocells(val_split, geocells_df),
        "test_5000": assign_geocells(test_split, geocells_df),
    }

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
            "train_1m": _country_summary(splits["train_1m"]),
            "val_200": _country_summary(splits["val_200"]),
            "test_5000": {
                **_country_summary(splits["test_5000"]),
                "frontier_100_rows": int(splits["test_5000"]["is_frontier_100"].sum()),
            },
        },
        "geocells": {
            "count": int(len(geocells_df)),
            "unique_countries": int(geocells_df["country_iso2"].nunique()),
            "train_count_min": int(geocells_df["train_count"].min()),
            "train_count_median": float(geocells_df["train_count"].median()),
            "radius_p90_km_median": round(float(geocells_df["radius_p90_km"].median()), 2),
        },
    }
    return splits, geocells_df, manifest


def build_oof_split_from_frames(
    raw_train: pd.DataFrame,
    train_1m: pd.DataFrame,
    val_200: pd.DataFrame,
    test_5000: pd.DataFrame,
    geocells_df: pd.DataFrame,
    oof_size: int = 400_000,
    max_per_country: int = 18_000,
    min_eval_km: float = 1.0,
    seed: int = 142,
) -> tuple[pd.DataFrame, dict]:
    """Build a leakage-filtered out-of-fold split disjoint from train_1m, val_200, and test_5000."""
    clean_raw = clean_metadata_frame(raw_train)
    excluded_ids = set(train_1m["id"].astype(str)) | set(val_200["id"].astype(str)) | set(test_5000["id"].astype(str))
    pool = clean_raw.loc[~clean_raw["id"].isin(excluded_ids)].reset_index(drop=True)

    eval_ref = pd.concat([val_200[["latitude", "longitude"]], test_5000[["latitude", "longitude"]]], ignore_index=True)
    eval_nn_km = nearest_train_distance_km(
        eval_ref["latitude"].to_numpy(),
        eval_ref["longitude"].to_numpy(),
        pool["latitude"].to_numpy(),
        pool["longitude"].to_numpy(),
    )
    keep_mask = eval_nn_km >= min_eval_km
    dropped_eval_leak = int((~keep_mask).sum())
    pool = pool.loc[keep_mask].reset_index(drop=True)
    kept_nn_km = eval_nn_km[keep_mask]

    pos = stratified_sample_indices(pool, oof_size, alpha=0.7, max_per_country=max_per_country, seed=seed)
    oof_split = assign_geocells(pool.iloc[pos].reset_index(drop=True), geocells_df)
    summary = {
        "rows": int(len(oof_split)),
        "unique_countries": int(oof_split["country_iso2"].nunique()),
        "overlap_with_existing": int(len(set(oof_split["id"].astype(str)) & excluded_ids)),
        "dropped_eval_leakage": dropped_eval_leak,
        "min_eval_km": round(float(kept_nn_km[pos].min()), 4) if len(pos) else None,
    }
    return oof_split, summary


def build_phase2d_splits_from_frames(
    raw_train: pd.DataFrame,
    train_1m: pd.DataFrame,
    detective_oof: pd.DataFrame,
    val_200: pd.DataFrame,
    test_5000: pd.DataFrame,
    extra_train_size: int = 1_500_000,
    total_cells: int = 12_000,
    min_cell_size: int = 25,
    min_eval_km: float = 1.0,
    seed: int = 242,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit 12k geocells on clean_train and sample an extra 1.5M train split disjoint from all existing splits."""
    clean_train = clean_metadata_frame(raw_train)
    geocells_12k_df = fit_geocells(clean_train, total_cells=total_cells, min_cell_size=min_cell_size, seed=42)

    excluded_ids = (
        set(train_1m["id"].astype(str))
        | set(detective_oof["id"].astype(str))
        | set(val_200["id"].astype(str))
        | set(test_5000["id"].astype(str))
    )
    pool = clean_train.loc[~clean_train["id"].isin(excluded_ids)].reset_index(drop=True)

    eval_ref = pd.concat([val_200[["latitude", "longitude"]], test_5000[["latitude", "longitude"]]], ignore_index=True)
    eval_nn_km = nearest_train_distance_km(
        eval_ref["latitude"].to_numpy(dtype=np.float64),
        eval_ref["longitude"].to_numpy(dtype=np.float64),
        pool["latitude"].to_numpy(dtype=np.float64),
        pool["longitude"].to_numpy(dtype=np.float64),
    )
    keep_mask = eval_nn_km >= min_eval_km
    dropped_eval_leak = int((~keep_mask).sum())
    pool = pool.loc[keep_mask].reset_index(drop=True)
    kept_nn_km = eval_nn_km[keep_mask]

    pos = stratified_sample_indices(pool, extra_train_size, alpha=0.75, max_per_country=75_000, seed=seed)
    train_extra_df = assign_geocells(pool.iloc[pos].reset_index(drop=True), geocells_12k_df)

    overlap_count = int(len(set(train_extra_df["id"].astype(str)) & excluded_ids))
    assert overlap_count == 0
    min_kept_km = round(float(kept_nn_km[pos].min()), 4) if len(pos) else None
    if min_kept_km is not None:
        assert min_kept_km >= min_eval_km

    manifest = {
        "clean_train_rows": int(len(clean_train)),
        "pool_after_exclusion": int(len(pool)),
        "overlap": overlap_count,
        "dropped_eval_leakage": dropped_eval_leak,
        "min_eval_km": min_kept_km,
        "train_extra_1m5": _country_summary(train_extra_df),
        "geocells_12k": {
            "count": int(len(geocells_12k_df)),
            "unique_countries": int(geocells_12k_df["country_iso2"].nunique()),
            "train_count_min": int(geocells_12k_df["train_count"].min()),
            "train_count_median": float(geocells_12k_df["train_count"].median()),
            "radius_p90_km_median": round(float(geocells_12k_df["radius_p90_km"].median()), 2),
        },
    }
    return train_extra_df, geocells_12k_df, manifest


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
    parser.add_argument("--oof-size", type=int, default=0, help="Build detective_oof.parquet disjoint from existing splits")
    parser.add_argument("--phase2d", action="store_true", help="Build geocells_12k.parquet and train_extra_1m5.parquet")
    parser.add_argument("--extra-train-size", type=int, default=1_500_000)
    parser.add_argument("--total-cells", type=int, default=12_000)
    parser.add_argument("--min-cell-size", type=int, default=25)
    args = parser.parse_args(argv)

    if args.local_only:
        train_path, test_path = args.raw_dir / "train.csv", args.raw_dir / "test.csv"
        if not (train_path.exists() and test_path.exists()):
            raise FileNotFoundError(f"Expected {train_path} and {test_path}; run without --local-only first")
    else:
        train_path, test_path = download_metadata(args.raw_dir)
        if args.download_only:
            print(f"Cached metadata:\n  train: {train_path}\n  test:  {test_path}")
            return

    if args.phase2d:
        train_1m = pd.read_parquet(args.output_dir / "train_1m.parquet")
        detective_oof = pd.read_parquet(args.output_dir / "detective_oof.parquet")
        val_200 = pd.read_parquet(args.output_dir / "val_200.parquet")
        test_5000 = pd.read_parquet(args.output_dir / "test_5000.parquet")
        train_extra_df, geocells_12k_df, manifest = build_phase2d_splits_from_frames(
            load_osv5m_csv(train_path),
            train_1m,
            detective_oof,
            val_200,
            test_5000,
            extra_train_size=args.extra_train_size,
            total_cells=args.total_cells,
            min_cell_size=args.min_cell_size,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "geocells_12k.parquet": geocells_12k_df,
            "train_extra_1m5.parquet": train_extra_df,
        }
        sha256s = {}
        for name, frame in artifacts.items():
            out_path = args.output_dir / name
            frame.to_parquet(out_path, index=False)
            sha256s[name] = _sha256_file(out_path)
        manifest["sha256"] = sha256s
        manifest_path = args.output_dir / "phase2d_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Phase 2D splits and geocells_12k to {args.output_dir}")
        return

    if args.oof_size > 0:
        train_1m = pd.read_parquet(args.output_dir / "train_1m.parquet")
        val_200 = pd.read_parquet(args.output_dir / "val_200.parquet")
        test_5000 = pd.read_parquet(args.output_dir / "test_5000.parquet")
        geocells_df = pd.read_parquet(args.output_dir / "geocells.parquet")
        oof_df, summary = build_oof_split_from_frames(
            load_osv5m_csv(train_path),
            train_1m,
            val_200,
            test_5000,
            geocells_df,
            oof_size=args.oof_size,
        )
        out_path = args.output_dir / "detective_oof.parquet"
        oof_df.to_parquet(out_path, index=False)
        print(f"Wrote {out_path}: {summary}")
        return

    splits, geocells_df, manifest = build_splits_from_frames(load_osv5m_csv(train_path), load_osv5m_csv(test_path))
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

    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote splits, geocells, and manifest to {args.output_dir}")


if __name__ == "__main__":
    main()
