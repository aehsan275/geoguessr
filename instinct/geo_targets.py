from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common.geo import EARTH_RADIUS_KM, latlon_to_xyz

OFFSET_DLAT_CLIP = 2.0
OFFSET_DLON_CLIP = 3.0
GEOGUESSR_SCORE_SCALE_KM = 1492.7


@dataclass(frozen=True)
class GeocellTable:
    geocell_ids: np.ndarray
    centroid_lats: np.ndarray
    centroid_lons: np.ndarray
    country_iso2: list[str]
    region_names: list[str]
    unique_countries: list[str]
    geocell_to_country_idx: np.ndarray

    @property
    def num_geocells(self) -> int:
        return int(len(self.geocell_ids))

    @property
    def num_countries(self) -> int:
        return len(self.unique_countries)


def load_geocell_table(geocells_path: Path) -> GeocellTable:
    """Load `geocells.parquet` sorted by `geocell_id` and build country lookup indices."""
    df = pd.read_parquet(geocells_path).sort_values("geocell_id").reset_index(drop=True)
    gids = df["geocell_id"].to_numpy(dtype=np.int64)
    if len(gids) == 0 or not np.array_equal(gids, np.arange(len(gids), dtype=np.int64)):
        raise ValueError("geocell_id must be contiguous 0..C-1")

    countries = [str(c) for c in df["country_iso2"]]
    regions = ["" if pd.isna(r) else str(r) for r in df["region_name"]]
    unique_countries = sorted(set(countries))
    country_to_idx = {c: i for i, c in enumerate(unique_countries)}
    g2c = np.array([country_to_idx[c] for c in countries], dtype=np.int64)

    return GeocellTable(
        geocell_ids=gids,
        centroid_lats=df["centroid_lat"].to_numpy(dtype=np.float64),
        centroid_lons=df["centroid_lon"].to_numpy(dtype=np.float64),
        country_iso2=countries,
        region_names=regions,
        unique_countries=unique_countries,
        geocell_to_country_idx=g2c,
    )


def build_haversine_soft_targets(
    table: GeocellTable,
    tau_km: float = 75.0,
    top_k: int = 64,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(neighbor_ids[C, K], neighbor_probs[C, K])` using Haversine distance decay."""
    if tau_km <= 0.0:
        raise ValueError(f"tau_km must be positive, got {tau_km}")
    n = table.num_geocells
    k = max(1, min(int(top_k), n))
    xyz = np.column_stack(latlon_to_xyz(table.centroid_lats, table.centroid_lons)).astype(np.float64)

    neighbor_ids = np.empty((n, k), dtype=np.int64)
    neighbor_probs = np.empty((n, k), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dots = np.clip(xyz[start:end] @ xyz.T, -1.0, 1.0)
        dists = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip((1.0 - dots) * 0.5, 0.0, 1.0)))
        for local_i in range(end - start):
            dists[local_i, start + local_i] = 0.0

        if k < n:
            top_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        else:
            top_idx = np.broadcast_to(np.arange(n, dtype=np.int64), (end - start, n)).copy()
        row_arange = np.arange(end - start)[:, None]
        top_dists = dists[row_arange, top_idx]
        order = np.argsort(top_dists, axis=1)
        sorted_idx = top_idx[row_arange, order]
        sorted_dists = top_dists[row_arange, order]

        weights = np.exp(-sorted_dists / float(tau_km))
        weights /= weights.sum(axis=1, keepdims=True)
        neighbor_ids[start:end] = sorted_idx
        neighbor_probs[start:end] = weights.astype(np.float32)

    return neighbor_ids, neighbor_probs


class GeocellAssigner:
    """Fast country-scoped nearest-geocell assigner matching `assign_geocells`."""

    def __init__(self, table: GeocellTable) -> None:
        from scipy.spatial import cKDTree

        self.table = table
        all_xyz = np.column_stack(latlon_to_xyz(table.centroid_lats, table.centroid_lons)).astype(np.float64)
        self._global_tree = cKDTree(all_xyz)
        self._all_ids = table.geocell_ids.astype(np.int64)
        self._country_trees: dict[str, tuple[cKDTree, np.ndarray]] = {}
        by_country: dict[str, list[int]] = {}
        for idx, c in enumerate(table.country_iso2):
            by_country.setdefault(c, []).append(idx)
        for c, idxs in by_country.items():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            self._country_trees[c] = (cKDTree(all_xyz[idx_arr]), self._all_ids[idx_arr])

    def assign_batch(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        countries: list[str] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assign `(geocell_ids, dlat, dlon)` for a batch of coordinates."""
        lats_f = np.asarray(lats, dtype=np.float64)
        lons_f = np.asarray(lons, dtype=np.float64)
        n = len(lats_f)
        if n == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )
        pts_xyz = np.column_stack(latlon_to_xyz(lats_f, lons_f))
        assigned = np.empty(n, dtype=np.int64)

        by_c: dict[str, list[int]] = {}
        for i, c in enumerate(countries):
            by_c.setdefault(str(c), []).append(i)
        for c, pos_list in by_c.items():
            pos = np.asarray(pos_list, dtype=np.int64)
            tree, ids = self._country_trees.get(c, (self._global_tree, self._all_ids))
            _, nn = tree.query(pts_xyz[pos])
            assigned[pos] = ids[nn]

        c_lats = self.table.centroid_lats[assigned]
        c_lons = self.table.centroid_lons[assigned]
        dlat = np.clip(lats_f - c_lats, -OFFSET_DLAT_CLIP, OFFSET_DLAT_CLIP).astype(np.float32)
        dlon = np.clip(((lons_f - c_lons + 180.0) % 360.0) - 180.0, -OFFSET_DLON_CLIP, OFFSET_DLON_CLIP).astype(
            np.float32
        )
        return assigned, dlat, dlon


def _xyz_to_latlon_scalar(xyz: np.ndarray) -> tuple[float, float]:
    norm = float(np.linalg.norm(xyz))
    if norm <= 1e-12:
        return 0.0, 0.0
    u = xyz / norm
    lat = float(np.rad2deg(np.arcsin(np.clip(u[2], -1.0, 1.0))))
    lon = float(np.rad2deg(np.arctan2(u[1], u[0])))
    return lat, lon


def decode_bayes_optimal_coord(
    row_probs: np.ndarray,
    dlat: float,
    dlon: float,
    table: GeocellTable,
    top_m: int = 128,
    score_scale_km: float = GEOGUESSR_SCORE_SCALE_KM,
    refine_steps: int = 3,
) -> tuple[float, float, int, float]:
    """Choose the spherical coordinate maximizing E[5000 * exp(-d / score_scale_km)] over top-M cells."""
    p = np.asarray(row_probs, dtype=np.float64)
    m = max(1, min(int(top_m), table.num_geocells))
    if m < table.num_geocells:
        idx_m = np.argpartition(-p, kth=m - 1)[:m]
        idx_m = idx_m[np.argsort(-p[idx_m])]
    else:
        idx_m = np.argsort(-p)[:m]

    top1_gid = int(idx_m[0])
    top1_lat = float(np.clip(table.centroid_lats[top1_gid] + dlat, -90.0, 90.0))
    top1_lon = float(((table.centroid_lons[top1_gid] + dlon + 180.0) % 360.0) - 180.0)

    lats_m = table.centroid_lats[idx_m].astype(np.float64).copy()
    lons_m = table.centroid_lons[idx_m].astype(np.float64).copy()
    lats_m[0] = top1_lat
    lons_m[0] = top1_lon

    xyz_m = np.column_stack(latlon_to_xyz(lats_m, lons_m)).astype(np.float64)
    w_m = np.clip(p[idx_m], 0.0, None)
    w_sum = float(w_m.sum())
    if w_sum <= 1e-12:
        return top1_lat, top1_lon, top1_gid, 5000.0
    w_m /= w_sum

    dots = np.clip(xyz_m @ xyz_m.T, -1.0, 1.0)
    dists = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip((1.0 - dots) * 0.5, 0.0, 1.0)))
    exp_scores = (np.exp(-dists / float(score_scale_km)) @ w_m) * 5000.0
    best_i = int(np.argmax(exp_scores))
    y_cur = xyz_m[best_i].copy()
    best_score = float(exp_scores[best_i])

    for _ in range(max(0, int(refine_steps))):
        d_dots = np.clip(xyz_m @ y_cur, -1.0, 1.0)
        d_cur = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip((1.0 - d_dots) * 0.5, 0.0, 1.0)))
        u_w = w_m * np.exp(-d_cur / float(score_scale_km)) / np.maximum(d_cur, 25.0)
        prop = u_w @ xyz_m
        p_norm = float(np.linalg.norm(prop))
        if p_norm <= 1e-12:
            break
        y_prop = prop / p_norm
        p_dots = np.clip(xyz_m @ y_prop, -1.0, 1.0)
        d_prop = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip((1.0 - p_dots) * 0.5, 0.0, 1.0)))
        prop_score = float((np.exp(-d_prop / float(score_scale_km)) @ w_m) * 5000.0)
        if prop_score > best_score + 1e-6:
            y_cur = y_prop
            best_score = prop_score
        else:
            break

    final_dots = np.clip(xyz_m @ y_cur, -1.0, 1.0)
    best_gid = int(idx_m[int(np.argmax(final_dots))])
    lat_out, lon_out = _xyz_to_latlon_scalar(y_cur)
    return lat_out, lon_out, best_gid, round(best_score, 2)


def decode_predictions(
    probs: np.ndarray,
    offsets: np.ndarray,
    table: GeocellTable,
    top_k: int = 5,
    mode: str = "argmax",
    bayes_top_m: int = 128,
    score_scale_km: float = GEOGUESSR_SCORE_SCALE_KM,
) -> list[dict]:
    """Decode geocell probabilities `(B, C)` and offsets `(B, 2)` into top-k candidates."""
    if mode not in ("argmax", "bayes"):
        raise ValueError(f"Unknown decode mode {mode!r}; expected 'argmax' or 'bayes'")
    probs_arr = np.asarray(probs, dtype=np.float64)
    offsets_arr = np.asarray(offsets, dtype=np.float64)
    if probs_arr.ndim != 2 or offsets_arr.ndim != 2 or probs_arr.shape[0] != offsets_arr.shape[0]:
        raise ValueError(f"Incompatible shapes: probs={probs_arr.shape}, offsets={offsets_arr.shape}")

    k = max(1, min(int(top_k), table.num_geocells))
    results: list[dict] = []
    for i in range(probs_arr.shape[0]):
        row_probs = probs_arr[i]
        if k < table.num_geocells:
            cand_idx = np.argpartition(-row_probs, kth=k - 1)[:k]
            cand_idx = cand_idx[np.argsort(-row_probs[cand_idx])]
        else:
            cand_idx = np.argsort(-row_probs)[:k]

        dlat = float(np.clip(offsets_arr[i, 0], -OFFSET_DLAT_CLIP, OFFSET_DLAT_CLIP))
        dlon = float(np.clip(offsets_arr[i, 1], -OFFSET_DLON_CLIP, OFFSET_DLON_CLIP))

        top_list: list[dict] = []
        for rank, gid in enumerate(cand_idx):
            gid_int = int(gid)
            c_lat = float(table.centroid_lats[gid_int])
            c_lon = float(table.centroid_lons[gid_int])
            if rank == 0:
                lat = float(np.clip(c_lat + dlat, -90.0, 90.0))
                lon = float(((c_lon + dlon + 180.0) % 360.0) - 180.0)
            else:
                lat, lon = c_lat, c_lon
            top_list.append(
                {
                    "geocell_id": gid_int,
                    "country_iso2": table.country_iso2[gid_int],
                    "region": table.region_names[gid_int],
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "confidence": round(float(row_probs[gid_int]), 6),
                }
            )

        best = top_list[0]
        if mode == "bayes":
            b_lat, b_lon, b_gid, exp_score = decode_bayes_optimal_coord(
                row_probs,
                dlat,
                dlon,
                table,
                top_m=bayes_top_m,
                score_scale_km=score_scale_km,
            )
            results.append(
                {
                    "pred_geocell_id": b_gid,
                    "pred_country_iso2": table.country_iso2[b_gid],
                    "pred_lat": round(b_lat, 5),
                    "pred_lon": round(b_lon, 5),
                    "top1_confidence": best["confidence"],
                    "expected_score_5000": exp_score,
                    "top5": top_list,
                }
            )
        else:
            results.append(
                {
                    "pred_geocell_id": best["geocell_id"],
                    "pred_country_iso2": best["country_iso2"],
                    "pred_lat": best["lat"],
                    "pred_lon": best["lon"],
                    "top1_confidence": best["confidence"],
                    "top5": top_list,
                }
            )
    return results
