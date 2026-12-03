from dataclasses import dataclass
import json
import math
import re

ZOOM_TAG_RE = re.compile(r"<zoom>(.*?)</zoom>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ZoomBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area_fraction(self) -> float:
        return ((self.x2 - self.x1) * (self.y2 - self.y1)) / 1_000_000.0


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_zoom_tag(text: str) -> tuple[ZoomBox | None, str | None]:
    """Parse `<zoom>[x1, y1, x2, y2]</zoom>`; returns (None, None) when absent."""
    matches = ZOOM_TAG_RE.findall(text)
    if not matches:
        return None, None
    if len(matches) > 1:
        return None, "multiple <zoom> tags"

    try:
        coords = json.loads(matches[0].strip())
    except json.JSONDecodeError:
        return None, "invalid <zoom> JSON"

    if not isinstance(coords, list) or len(coords) != 4 or not all(_is_finite_number(c) for c in coords):
        return None, "expected 4 finite numbers in <zoom>"

    return ZoomBox(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])), None


def validate_zoom_box(
    box: ZoomBox,
    min_area_frac: float = 0.02,
    max_area_frac: float = 0.40,
) -> tuple[bool, str | None]:
    """Verify normalized [0, 1000] bounds, orientation, and allowed area fraction."""
    coords = (box.x1, box.y1, box.x2, box.y2)
    if not all(math.isfinite(c) for c in coords):
        return False, "non-finite zoom coordinates"
    if box.x1 < 0.0 or box.y1 < 0.0 or box.x2 > 1000.0 or box.y2 > 1000.0:
        return False, "zoom coordinates out of [0, 1000]"
    if box.x1 >= box.x2 or box.y1 >= box.y2:
        return False, "inverted or zero-area zoom box"

    area = box.area_fraction
    if area < min_area_frac - 1e-12 or area > max_area_frac + 1e-12:
        return False, f"zoom area {area:.3f} outside [{min_area_frac:.2f}, {max_area_frac:.2f}]"
    return True, None
