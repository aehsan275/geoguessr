from dataclasses import dataclass
import json
import math
import re

import numpy as np

from common.geo import haversine_km, normalize_country_iso2
from detective.zoom_env import ZoomBox, validate_zoom_box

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


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_final_completion(text: str, min_clues_len: int = 15) -> ParsedCompletion:
    """Parse `<clues>` and `<guess>` JSON from a Detective model completion."""
    clues_matches = CLUES_TAG_RE.findall(text)
    guess_matches = GUESS_TAG_RE.findall(text)

    clues: str | None = None
    clues_ok = False
    clues_err: str | None = None
    if not clues_matches:
        clues_err = "missing <clues>"
    elif len(clues_matches) > 1:
        clues_err = "multiple <clues> tags"
    else:
        clues = clues_matches[0].strip()
        if len(clues) >= min_clues_len:
            clues_ok = True
        else:
            clues_err = f"<clues> shorter than {min_clues_len} chars"

    country_raw: str | None = None
    country_iso2: str | None = None
    lat: float | None = None
    lon: float | None = None
    guess_ok = False
    guess_err: str | None = None

    if not guess_matches:
        guess_err = "missing <guess>"
    elif len(guess_matches) > 1:
        guess_err = "multiple <guess> tags"
    else:
        try:
            payload = json.loads(guess_matches[0].strip())
        except json.JSONDecodeError:
            payload = None
            guess_err = "invalid <guess> JSON"

        if payload is not None:
            if not isinstance(payload, dict):
                guess_err = "<guess> must be a JSON object"
            else:
                raw_country = payload.get("country")
                raw_lat = payload.get("lat")
                raw_lon = payload.get("lon")
                if not isinstance(raw_country, str) or not raw_country.strip():
                    guess_err = "missing or empty country"
                elif not (_is_finite_number(raw_lat) and _is_finite_number(raw_lon)):
                    guess_err = "lat/lon must be finite numbers"
                elif not (-90.0 <= float(raw_lat) <= 90.0 and -180.0 <= float(raw_lon) <= 180.0):
                    guess_err = "lat/lon out of bounds"
                else:
                    country_raw = raw_country.strip()
                    country_iso2 = normalize_country_iso2(country_raw)
                    lat = float(raw_lat)
                    lon = float(raw_lon)
                    guess_ok = True

    format_valid = clues_ok and guess_ok
    error_reason = guess_err or clues_err
    return ParsedCompletion(
        clues=clues,
        country_raw=country_raw,
        country_iso2=country_iso2,
        lat=lat,
        lon=lon,
        has_valid_guess=guess_ok,
        format_valid=format_valid,
        error_reason=error_reason,
    )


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
    zoom_err: str | None = None
    if used_zoom:
        if zoom_box is None:
            zoom_valid, zoom_err = False, "missing zoom box"
        else:
            zoom_valid, zoom_err = validate_zoom_box(zoom_box)
    else:
        zoom_valid = True

    all_format_ok = parsed.format_valid and zoom_valid
    r_format = 0.1 if all_format_ok else -0.5

    if parsed.has_valid_guess:
        d_km = haversine_km(parsed.lat, parsed.lon, gt_lat, gt_lon)
        r_geo = math.exp(-d_km / 2000.0)
        r_fine = 0.15 * math.exp(-d_km / 150.0)
        gt_iso2 = normalize_country_iso2(gt_country)
        country_match = parsed.country_iso2 is not None and gt_iso2 is not None and parsed.country_iso2 == gt_iso2
        r_country = 0.15 if country_match else 0.0
    else:
        d_km = None
        r_geo = 0.0
        r_fine = 0.0
        country_match = False
        r_country = 0.0

    total = r_format + r_geo + r_fine + r_country
    return RewardBreakdown(
        total=total,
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
    boxes = zoom_boxes if zoom_boxes is not None else [None] * n
    zooms = used_zooms if used_zooms is not None else [False] * n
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

    metrics = {
        "format_pass_rate": sum(b.format_valid and b.zoom_valid for b in breakdowns) / n,
        "mean_reward": float(np.mean(rewards)),
        "median_km": float(np.median(distances)) if distances else float("nan"),
        "country_acc": sum(b.country_match for b in breakdowns) / n,
        "zoom_valid_rate": sum(zoom_attempts) / len(zoom_attempts) if zoom_attempts else 1.0,
    }
    return rewards, metrics

