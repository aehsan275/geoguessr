import argparse
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

from common.geo import haversine_km, latlon_to_xyz, xyz_to_latlon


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
    alloc = {c: 1 for c in countries}
    remaining = min(total_cells, sum(caps.values())) - len(countries)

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
            rem_order = sorted(
                range(len(free)),
                key=lambda i: (-(quotas[i] - np.floor(quotas[i])), free[i]),
            )
            for idx in rem_order[:remaining]:
                c = free[idx]
                alloc[c] += 1
                remaining -= 1

    return alloc


def _majority_region(series: pd.Series | None, fallback: str) -> str:
    if series is None:
        return fallback
    values = [str(v).strip() for v in series if pd.notna(v) and str(v).strip()]
    if not values:
        return fallback
    return Counter(values).most_common(1)[0][0]


def fit_geocells(
    df: pd.DataFrame,
    total_cells: int = 5000,
    min_cell_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit country-scoped spherical geocells on training coordinates."""
    counts = df["country_iso2"].value_counts().to_dict()
    alloc = allocate_cells_per_country(counts, total_cells=total_cells, min_cell_size=min_cell_size)

    rows = []
    geocell_id = 0
    has_region = "region" in df.columns

    for country, group in df.groupby("country_iso2", sort=True):
        k_c = alloc.get(country, 0)
        if k_c <= 0:
            continue
        lats = group["latitude"].to_numpy(dtype=np.float64)
        lons = group["longitude"].to_numpy(dtype=np.float64)
        x, y, z = latlon_to_xyz(lats, lons)
        xyz = np.column_stack((x, y, z))
        regions = group["region"] if has_region else None

        if k_c == 1 or len(group) <= 1:
            mean_xyz = xyz.mean(axis=0)
            c_lat, c_lon = xyz_to_latlon(mean_xyz[0], mean_xyz[1], mean_xyz[2])
            dists = haversine_km(lats, lons, c_lat, c_lon)
            rows.append(
                {
                    "geocell_id": geocell_id,
                    "country_iso2": country,
                    "region_name": _majority_region(regions, country),
                    "centroid_lat": c_lat,
                    "centroid_lon": c_lon,
                    "train_count": int(len(group)),
                    "radius_p90_km": float(np.percentile(dists, 90)),
                }
            )
            geocell_id += 1
            continue

        km = MiniBatchKMeans(
            n_clusters=k_c,
            random_state=seed,
            batch_size=min(4096, len(group)),
            n_init=3,
        )
        labels = km.fit_predict(xyz)
        for cid in range(k_c):
            mask = labels == cid
            if mask.any():
                center = xyz[mask].mean(axis=0)
                c_lat, c_lon = xyz_to_latlon(center[0], center[1], center[2])
                dists = haversine_km(lats[mask], lons[mask], c_lat, c_lon)
                p90 = float(np.percentile(dists, 90))
                reg_slice = regions.iloc[mask] if regions is not None else None
                reg_name = _majority_region(reg_slice, country)
                count = int(mask.sum())
            else:
                center = km.cluster_centers_[cid]
                c_lat, c_lon = xyz_to_latlon(center[0], center[1], center[2])
                p90 = 0.0
                reg_name = country
                count = 0

            rows.append(
                {
                    "geocell_id": geocell_id,
                    "country_iso2": country,
                    "region_name": reg_name,
                    "centroid_lat": c_lat,
                    "centroid_lon": c_lon,
                    "train_count": count,
                    "radius_p90_km": p90,
                }
            )
            geocell_id += 1

    geocells = pd.DataFrame(rows)
    return geocells.astype(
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

    cx, cy, cz = latlon_to_xyz(
        geocells_df["centroid_lat"].to_numpy(dtype=np.float64),
        geocells_df["centroid_lon"].to_numpy(dtype=np.float64),
    )
    all_xyz = np.column_stack((cx, cy, cz))
    all_ids = geocells_df["geocell_id"].to_numpy(dtype=np.int32)
    global_tree = cKDTree(all_xyz)

    country_trees: dict[str, tuple[cKDTree, np.ndarray]] = {}
    for country, grp in geocells_df.groupby("country_iso2", sort=False):
        idx = grp.index.to_numpy()
        country_trees[country] = (cKDTree(all_xyz[idx]), geocells_df.loc[idx, "geocell_id"].to_numpy(dtype=np.int32))

    px, py, pz = latlon_to_xyz(
        out["latitude"].to_numpy(dtype=np.float64),
        out["longitude"].to_numpy(dtype=np.float64),
    )
    pts_xyz = np.column_stack((px, py, pz))
    assigned = np.empty(n, dtype=np.int32)

    for country, idx in out.groupby("country_iso2", sort=False).groups.items():
        pos = out.index.get_indexer(idx)
        if country in country_trees:
            tree, ids = country_trees[country]
            _, nn = tree.query(pts_xyz[pos])
            assigned[pos] = ids[nn]
        else:
            _, nn = global_tree.query(pts_xyz[pos])
            assigned[pos] = all_ids[nn]

    id_to_lat = geocells_df.set_index("geocell_id")["centroid_lat"]
    id_to_lon = geocells_df.set_index("geocell_id")["centroid_lon"]
    c_lats = id_to_lat.loc[assigned].to_numpy(dtype=np.float64)
    c_lons = id_to_lon.loc[assigned].to_numpy(dtype=np.float64)

    out["geocell_id"] = assigned
    out["dlat"] = (out["latitude"].to_numpy(dtype=np.float64) - c_lats).astype(np.float32)
    dlon = ((out["longitude"].to_numpy(dtype=np.float64) - c_lons + 180.0) % 360.0) - 180.0
    out["dlon"] = dlon.astype(np.float32)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit country-scoped spherical geocells.")
    parser.add_argument("--input", required=True, help="Parquet file with latitude, longitude, country_iso2")
    parser.add_argument("--output", default="data/splits/geocells.parquet")
    parser.add_argument("--total-cells", type=int, default=5000)
    parser.add_argument("--min-cell-size", type=int, default=50)
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.input)
    geocells = fit_geocells(df, total_cells=args.total_cells, min_cell_size=args.min_cell_size)
    geocells.to_parquet(args.output, index=False)
    print(f"Wrote {len(geocells)} geocells to {args.output}")


if __name__ == "__main__":
    main()
