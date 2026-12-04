import re

import numpy as np
import pycountry

EARTH_RADIUS_KM = 6371.0088

COUNTRY_ALIASES = {
    "uk": "GB",
    "great britain": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",
    "usa": "US",
    "u s a": "US",
    "u s": "US",
    "united states of america": "US",
    "uae": "AE",
    "south korea": "KR",
    "republic of korea": "KR",
    "korea south": "KR",
    "north korea": "KP",
    "korea north": "KP",
    "russia": "RU",
    "russian federation": "RU",
    "czechia": "CZ",
    "czech republic": "CZ",
    "turkey": "TR",
    "turkiye": "TR",
    "türkiye": "TR",
    "taiwan": "TW",
    "vietnam": "VN",
    "iran": "IR",
    "bolivia": "BO",
    "venezuela": "VE",
    "tanzania": "TZ",
    "moldova": "MD",
    "laos": "LA",
    "syria": "SY",
    "palestine": "PS",
    "kosovo": "XK",
    "xk": "XK",
    "ivory coast": "CI",
    "cote d ivoire": "CI",
    "côte d ivoire": "CI",
    "dr congo": "CD",
    "drc": "CD",
    "democratic republic of the congo": "CD",
    "congo kinshasa": "CD",
    "republic of the congo": "CG",
    "congo brazzaville": "CG",
    "cape verde": "CV",
    "swaziland": "SZ",
    "eswatini": "SZ",
    "macedonia": "MK",
    "north macedonia": "MK",
    "burma": "MM",
    "myanmar": "MM",
    "macau": "MO",
    "macao": "MO",
    "hong kong": "HK",
    "brunei": "BN",
    "vatican": "VA",
    "vatican city": "VA",
    "micronesia": "FM",
    "curacao": "CW",
    "curaçao": "CW",
    "reunion": "RE",
    "réunion": "RE",
}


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


def _clean_country_key(raw: str) -> str:
    cleaned = re.sub(r"[._,'’\-]+", " ", raw.strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_country_iso2(raw: str | None) -> str | None:
    """Resolve country names, ISO-3 codes, and GeoGuessr aliases to ISO-2."""
    if raw is None or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    key = _clean_country_key(text)
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]

    if len(text) == 2 and text.isascii() and text.isalpha():
        code = text.upper()
        if code == "XK" or pycountry.countries.get(alpha_2=code) is not None:
            return code

    try:
        return pycountry.countries.lookup(text).alpha_2
    except LookupError:
        return None

