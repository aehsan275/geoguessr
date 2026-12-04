from dataclasses import dataclass
import json
import math
import re

import numpy as np

from common.geo import haversine_km, normalize_country_iso2
from detective.zoom_env import ZoomBox, is_finite_number, validate_zoom_box

CLUES_TAG_RE = re.compile(r"<clues>(.*?)</clues>", re.DOTALL | re.IGNORECASE)
GUESS_TAG_RE = re.compile(r"<guess>(.*?)</guess>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedCompletion:
    clues: str | None
    country_raw: str | None
    country_iso2: str | None
    lat: float | None
    lon: float | None
    has_valid_guess: bool
    format_valid: bool
    error_reason: str | None


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    r_format: float
    r_geo: float
    r_fine: float
    r_country: float
    distance_km: float | None
    country_match: bool
    format_valid: bool
    zoom_valid: bool
    error_reason: str | None


def _parse_clues(text: str, min_len: int) -> tuple[str | None, bool, str | None]:
    matches = CLUES_TAG_RE.findall(text)
    if not matches:
        return None, False, "missing <clues>"
    if len(matches) > 1:
        return None, False, "multiple <clues> tags"
    clues = matches[0].strip()
    if len(clues) < min_len:
        return clues, False, f"<clues> shorter than {min_len} chars"
    return clues, True, None


def _parse_guess(text: str) -> tuple[str | None, str | None, float | None, float | None, str | None]:
    matches = GUESS_TAG_RE.findall(text)
    if not matches:
        return None, None, None, None, "missing <guess>"
    if len(matches) > 1:
        return None, None, None, None, "multiple <guess> tags"
    try:
        payload = json.loads(matches[0].strip())
    except json.JSONDecodeError:
        return None, None, None, None, "invalid <guess> JSON"
    if not isinstance(payload, dict):
        return None, None, None, None, "<guess> must be a JSON object"

    country, lat, lon = payload.get("country"), payload.get("lat"), payload.get("lon")
    if not isinstance(country, str) or not country.strip():
        return None, None, None, None, "missing or empty country"
    if not (is_finite_number(lat) and is_finite_number(lon)):
        return None, None, None, None, "lat/lon must be finite numbers"
    lat_f, lon_f = float(lat), float(lon)
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None, None, None, None, "lat/lon out of bounds"

    country_raw = country.strip()
    return country_raw, normalize_country_iso2(country_raw), lat_f, lon_f, None


def parse_final_completion(text: str, min_clues_len: int = 15) -> ParsedCompletion:
    """Parse `<clues>` and `<guess>` JSON from a Detective completion."""
    clues, clues_ok, clues_err = _parse_clues(text, min_clues_len)
    country_raw, country_iso2, lat, lon, guess_err = _parse_guess(text)
    guess_ok = guess_err is None
    return ParsedCompletion(
        clues=clues,
        country_raw=country_raw,
        country_iso2=country_iso2,
        lat=lat,
        lon=lon,
        has_valid_guess=guess_ok,
        format_valid=clues_ok and guess_ok,
        error_reason=guess_err or clues_err,
    )


def score_completion(
    text: str,
    gt_lat: float,
    gt_lon: float,
    gt_country: str,
    zoom_box: ZoomBox | None = None,
    used_zoom: bool = False,
) -> RewardBreakdown:
    """Compute the 4-part verifiable GRPO reward with partial spatial credit."""
    parsed = parse_final_completion(text)
    if used_zoom:
        zoom_valid, zoom_err = (False, "missing zoom box") if zoom_box is None else validate_zoom_box(zoom_box)
    else:
        zoom_valid, zoom_err = True, None

    r_format = 0.1 if (parsed.format_valid and zoom_valid) else -0.5
    d_km: float | None = None
    r_geo = r_fine = r_country = 0.0
    country_match = False

    if parsed.has_valid_guess:
        d_km = haversine_km(parsed.lat, parsed.lon, gt_lat, gt_lon)
        r_geo = math.exp(-d_km / 2000.0)
        r_fine = 0.15 * math.exp(-d_km / 150.0)
        gt_iso2 = normalize_country_iso2(gt_country)
        country_match = parsed.country_iso2 is not None and parsed.country_iso2 == gt_iso2
        r_country = 0.15 if country_match else 0.0

    return RewardBreakdown(
        total=r_format + r_geo + r_fine + r_country,
        r_format=r_format,
        r_geo=r_geo,
        r_fine=r_fine,
        r_country=r_country,
        distance_km=d_km,
        country_match=country_match,
        format_valid=parsed.format_valid,
        zoom_valid=zoom_valid,
        error_reason=parsed.error_reason or zoom_err,
    )


def compute_batch_rewards(
    completions: list[str],
    gt_lats: list[float],
    gt_lons: list[float],
    gt_countries: list[str],
    zoom_boxes: list[ZoomBox | None] | None = None,
    used_zooms: list[bool] | None = None,
) -> tuple[list[float], dict[str, float]]:
    """Score a GRPO batch and aggregate diagnostic metrics."""
    n = len(completions)
    boxes = [None] * n if zoom_boxes is None else zoom_boxes
    zooms = [False] * n if used_zooms is None else used_zooms
    if not (len(gt_lats) == len(gt_lons) == len(gt_countries) == len(boxes) == len(zooms) == n):
        raise ValueError("Batch input lengths must match")
    if n == 0:
        return [], {
            "format_pass_rate": 0.0,
            "mean_reward": 0.0,
            "median_km": float("nan"),
            "country_acc": 0.0,
            "zoom_valid_rate": 1.0,
        }

    breakdowns = [
        score_completion(text, lat, lon, country, zoom_box=box, used_zoom=used)
        for text, lat, lon, country, box, used in zip(completions, gt_lats, gt_lons, gt_countries, boxes, zooms)
    ]
    rewards = [b.total for b in breakdowns]
    distances = [b.distance_km for b in breakdowns if b.distance_km is not None]
    zoom_attempts = [b.zoom_valid for b, used in zip(breakdowns, zooms) if used]

    return rewards, {
        "format_pass_rate": sum(b.format_valid and b.zoom_valid for b in breakdowns) / n,
        "mean_reward": float(np.mean(rewards)),
        "median_km": float(np.median(distances)) if distances else float("nan"),
        "country_acc": sum(b.country_match for b in breakdowns) / n,
        "zoom_valid_rate": sum(zoom_attempts) / len(zoom_attempts) if zoom_attempts else 1.0,
    }
