from dataclasses import dataclass
import json
import math
import re

from PIL import Image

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


def is_finite_number(value) -> bool:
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

    if not isinstance(coords, list) or len(coords) != 4 or not all(is_finite_number(c) for c in coords):
        return None, "expected 4 finite numbers in <zoom>"

    return ZoomBox(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])), None


def validate_zoom_box(
    box: ZoomBox,
    min_area_frac: float = 0.0025,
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


def _clamp_span(start: int, end: int, limit: int, min_span: int) -> tuple[int, int]:
    start = max(0, min(start, limit))
    end = max(start, min(end, limit))
    span = min(min_span, limit)
    if end - start < span:
        center = (start + end) // 2
        start = max(0, min(center - span // 2, limit - span))
        end = start + span
    return start, end


def crop_native_resolution(image: Image.Image, box: ZoomBox, min_px: int = 32) -> Image.Image:
    """Crop normalized [0, 1000] bbox from the full native-resolution image."""
    w, h = image.size
    left = round((box.x1 / 1000.0) * w)
    top = round((box.y1 / 1000.0) * h)
    right = round((box.x2 / 1000.0) * w)
    bottom = round((box.y2 / 1000.0) * h)

    left, right = _clamp_span(left, right, w, min_px)
    top, bottom = _clamp_span(top, bottom, h, min_px)
    return image.crop((left, top, right, bottom))


def resize_turn1_view(image: Image.Image, max_side: int = 560) -> Image.Image:
    """Downscale image preserving aspect ratio for Turn 1 overview."""
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image.copy()
    scale = max_side / float(longest)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def find_salient_zoom_box(image: Image.Image) -> ZoomBox:
    """Return the highest-gradient 300x300 window on a 3x3 grid in [0, 1000] coords."""
    import numpy as np

    small = resize_turn1_view(image, max_side=256).convert("L")
    arr = np.asarray(small, dtype=np.float32)
    h, w = arr.shape
    if h < 2 or w < 2:
        return ZoomBox(350, 350, 650, 650)

    grad = np.zeros_like(arr)
    grad[:, :-1] += np.abs(arr[:, 1:] - arr[:, :-1])
    grad[:-1, :] += np.abs(arr[1:, :] - arr[:-1, :])

    # 3x3 grid of 300x300 windows in [0, 1000] space (centers at 200, 500, 800)
    best_score = -1.0
    best_box = ZoomBox(350, 350, 650, 650)
    for gy in (50, 350, 650):
        y1_px = max(0, min(h - 1, int(round(gy * h / 1000.0))))
        y2_px = max(y1_px + 1, min(h, int(round((gy + 300) * h / 1000.0))))
        for gx in (50, 350, 650):
            x1_px = max(0, min(w - 1, int(round(gx * w / 1000.0))))
            x2_px = max(x1_px + 1, min(w, int(round((gx + 300) * w / 1000.0))))
            score = float(grad[y1_px:y2_px, x1_px:x2_px].mean())
            if score > best_score:
                best_score = score
                best_box = ZoomBox(gx, gy, gx + 300, gy + 300)
    return best_box

