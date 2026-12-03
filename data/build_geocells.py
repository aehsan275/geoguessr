import argparse
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

from common.geo import haversine_km, latlon_to_xyz, xyz_to_latlon


def allocate_tempered_budget(
    counts: dict[str, int],
    caps: dict[str, int],
    target_total: int,
    alpha: float,
    initial: dict[str, int] | None = None,
) -> dict[str, int]:
    """Distribute `target_total` across keys proportional to `count ** alpha` within `caps`."""
    countries = sorted(counts)
    alloc = dict(initial) if initial is not None else {c: 0 for c in countries}
    remaining = min(target_total, sum(caps.values())) - sum(alloc.values())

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
            order = sorted(range(len(free)), key=lambda i: (-(quotas[i] - np.floor(quotas[i])), free[i]))
            for idx in order[:remaining]:
                alloc[free[idx]] += 1
                remaining -= 1

    return alloc


def allocate_cells_per_country(
    counts: dict[str, int],
    total_cells: int = 5000,
    alpha: float = 0.75,
    min_cell_size: int = 50,
) -> dict[str, int]:
    """Allocate geocell budget across countries with min-1 and capacity caps."""
    if not counts or total_cells <= 0:
        return {}
    countries = sorted(counts)
    if len(countries) >= total_cells:
        ranked = sorted(countries, key=lambda c: (-counts[c], c))[:total_cells]
        return {c: 1 for c in sorted(ranked)}

    caps = {c: max(1, counts[c] // max(1, min_cell_size)) for c in countries}
    initial = {c: 1 for c in countries}
    return allocate_tempered_budget(counts, caps, total_cells, alpha, initial=initial)


def _majority_region(series: pd.Series | None, fallback: str) -> str:
    if series is None:
        return fallback
    values = [str(v).strip() for v in series if pd.notna(v) and str(v).strip()]
    return Counter(values).most_common(1)[0][0] if values else fallback


def _cell_row(
    geocell_id: int,
    country: str,
    center_xyz: np.ndarray,
    lats: np.ndarray | None,
    lons: np.ndarray | None,
    regions: pd.Series | None,
) -> dict:
    c_lat, c_lon = xyz_to_latlon(center_xyz[0], center_xyz[1], center_xyz[2])
    if lats is not None and len(lats):
        p90 = float(np.percentile(haversine_km(lats, lons, c_lat, c_lon), 90))
        reg = _majority_region(regions, country)
        count = int(len(lats))
    else:
        p90, reg, count = 0.0, country, 0
    return {
        "geocell_id": geocell_id,
        "country_iso2": country,
        "region_name": reg,
        "centroid_lat": c_lat,
        "centroid_lon": c_lon,
        "train_count": count,
        "radius_p90_km": p90,
    }


def fit_geocells(
    df: pd.DataFrame,
    total_cells: int = 5000,
    min_cell_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit country-scoped spherical geocells on training coordinates."""
    alloc = allocate_cells_per_country(
        df["country_iso2"].value_counts().to_dict(),
        total_cells=total_cells,
        min_cell_size=min_cell_size,
    )
    rows = []
    geocell_id = 0
    has_region = "region" in df.columns

    for country, group in df.groupby("country_iso2", sort=True):
        k_c = alloc.get(country, 0)
        if k_c <= 0:
            continue
        lats = group["latitude"].to_numpy(dtype=np.float64)
        lons = group["longitude"].to_numpy(dtype=np.float64)
        xyz = np.column_stack(latlon_to_xyz(lats, lons))
        regions = group["region"] if has_region else None

        if k_c == 1 or len(group) <= 1:
            rows.append(_cell_row(geocell_id, country, xyz.mean(axis=0), lats, lons, regions))
            geocell_id += 1
            continue

        km = MiniBatchKMeans(n_clusters=k_c, random_state=seed, batch_size=min(4096, len(group)), n_init=3)
        labels = km.fit_predict(xyz)
        for cid in range(k_c):
            mask = labels == cid
            if mask.any():
                reg_slice = regions.iloc[mask] if regions is not None else None
                rows.append(_cell_row(geocell_id, country, xyz[mask].mean(axis=0), lats[mask], lons[mask], reg_slice))
            else:
                rows.append(_cell_row(geocell_id, country, km.cluster_centers_[cid], None, None, None))
            geocell_id += 1

    return pd.DataFrame(rows).astype(
        {
            "geocell_id": "int32",
            "country_iso2": "str",
            "region_name": "str",
            "centroid_lat": "float64",
            "centroid_lon": "float64",
            "train_count": "int64",
            "radius_p90_km": "float32",
        }
    )


def assign_geocells(df: pd.DataFrame, geocells_df: pd.DataFrame) -> pd.DataFrame:
    """Assign each row to its nearest same-country geocell (global fallback) + (dlat, dlon)."""
    out = df.copy()
    n = len(out)
    if n == 0:
        out["geocell_id"] = np.empty(0, dtype=np.int32)
        out["dlat"] = np.empty(0, dtype=np.float32)
        out["dlon"] = np.empty(0, dtype=np.float32)
        return out

    all_xyz = np.column_stack(
        latlon_to_xyz(
            geocells_df["centroid_lat"].to_numpy(dtype=np.float64),
            geocells_df["centroid_lon"].to_numpy(dtype=np.float64),
        )
    )
    all_ids = geocells_df["geocell_id"].to_numpy(dtype=np.int32)
    global_tree = cKDTree(all_xyz)

    country_trees = {
        country: (cKDTree(all_xyz[grp.index.to_numpy()]), geocells_df.loc[grp.index, "geocell_id"].to_numpy(dtype=np.int32))
        for country, grp in geocells_df.groupby("country_iso2", sort=False)
    }
    pts_xyz = np.column_stack(
        latlon_to_xyz(out["latitude"].to_numpy(dtype=np.float64), out["longitude"].to_numpy(dtype=np.float64))
    )
    assigned = np.empty(n, dtype=np.int32)

    for country, idx in out.groupby("country_iso2", sort=False).groups.items():
        pos = out.index.get_indexer(idx)
        tree, ids = country_trees.get(country, (global_tree, all_ids))
        _, nn = tree.query(pts_xyz[pos])
        assigned[pos] = ids[nn]

    centroids = geocells_df.set_index("geocell_id")
    c_lats = centroids["centroid_lat"].loc[assigned].to_numpy(dtype=np.float64)
    c_lons = centroids["centroid_lon"].loc[assigned].to_numpy(dtype=np.float64)

    out["geocell_id"] = assigned
    out["dlat"] = (out["latitude"].to_numpy(dtype=np.float64) - c_lats).astype(np.float32)
    out["dlon"] = (((out["longitude"].to_numpy(dtype=np.float64) - c_lons + 180.0) % 360.0) - 180.0).astype(np.float32)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit country-scoped spherical geocells.")
    parser.add_argument("--input", required=True, help="Parquet file with latitude, longitude, country_iso2")
    parser.add_argument("--output", default="data/splits/geocells.parquet")
    parser.add_argument("--total-cells", type=int, default=5000)
    parser.add_argument("--min-cell-size", type=int, default=50)
    args = parser.parse_args(argv)

    geocells = fit_geocells(pd.read_parquet(args.input), total_cells=args.total_cells, min_cell_size=args.min_cell_size)
    geocells.to_parquet(args.output, index=False)
    print(f"Wrote {len(geocells)} geocells to {args.output}")


if __name__ == "__main__":
    main()
