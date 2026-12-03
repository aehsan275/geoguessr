from dataclasses import dataclass
import json
import math
import re

from common.geo import normalize_country_iso2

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
