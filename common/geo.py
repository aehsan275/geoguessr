import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km for scalar floats or NumPy arrays."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
    dist = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    if np.ndim(dist) == 0:
        return float(dist)
    return dist


def geoguessr_score(distance_km, scale_km: float = 2000.0):
    """GeoGuessr world-map score in [0, 5000]."""
    score = 5000.0 * np.exp(-np.asarray(distance_km, dtype=np.float64) / scale_km)
    score = np.clip(score, 0.0, 5000.0)
    if np.ndim(score) == 0:
        return float(score)
    return score


def latlon_to_xyz(lat, lon):
    """Project geographic degrees onto the 3D unit sphere."""
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    cos_lat = np.cos(lat_r)
    return cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)


def xyz_to_latlon(x, y, z):
    """Project 3D unit-sphere coordinates back to (lat, lon) degrees."""
    norm = np.sqrt(x * x + y * y + z * z)
    x_u, y_u, z_u = x / norm, y / norm, np.clip(z / norm, -1.0, 1.0)
    lat = np.degrees(np.arcsin(z_u))
    lon = np.degrees(np.arctan2(y_u, x_u))
    if np.ndim(lat) == 0 and np.ndim(lon) == 0:
        return float(lat), float(lon)
    return lat, lon
