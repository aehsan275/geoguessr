from dataclasses import dataclass
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PHOTO_BYTES = 15 * 1024 * 1024
MIN_SIDE_PX = 128
MAX_SIDE_PX = 12000
MAX_TOTAL_PIXELS = 40_000_000
MAX_ASPECT_RATIO = 8.0
MIN_PIXEL_STD = 3.0
ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})


@dataclass
class PhotoValidationError(ValueError):
    """Structured error raised when an uploaded photo fails pre-inference validation."""

    message: str
    code: str

    def __str__(self) -> str:
        return self.message


def validate_uploaded_photo(raw_bytes: bytes, filename: str = "") -> tuple[Image.Image, dict]:
    """Validate uploaded image bytes and return an EXIF-stripped RGB `PIL.Image` + metadata."""
    if not raw_bytes:
        raise PhotoValidationError("Uploaded file is empty.", "empty_file")
    if len(raw_bytes) > MAX_PHOTO_BYTES:
        raise PhotoValidationError("File exceeds 15 MB size limit.", "file_too_large")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise PhotoValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG, WEBP.",
                    "unsupported_format",
                )
            w, h = img.size
            if w < MIN_SIDE_PX or h < MIN_SIDE_PX:
                raise PhotoValidationError(
                    f"Image dimensions ({w}x{h}) are too small; minimum side is {MIN_SIDE_PX}px.",
                    "dimensions_too_small",
                )
            if w > MAX_SIDE_PX or h > MAX_SIDE_PX or (w * h) > MAX_TOTAL_PIXELS:
                raise PhotoValidationError(
                    f"Image dimensions ({w}x{h}) exceed maximum allowed size.",
                    "dimensions_too_large",
                )
            ratio = max(w / max(1, h), h / max(1, w))
            if ratio > MAX_ASPECT_RATIO:
                raise PhotoValidationError(
                    f"Extreme aspect ratio ({ratio:.1f}:1); maximum allowed is {MAX_ASPECT_RATIO:.0f}:1.",
                    "extreme_aspect_ratio",
                )
            img.load()

            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            # Copy pixel buffer into a fresh Image so all EXIF/GPS/XMP metadata is stripped.
            clean_img = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except PhotoValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise PhotoValidationError(
            "Image exceeds maximum allowed pixel count.",
            "dimensions_too_large",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise PhotoValidationError(f"Corrupt or unreadable image file: {exc}", "corrupt_image") from exc

    arr = np.asarray(clean_img, dtype=np.float32)
    pixel_std = float(arr.std())
    if pixel_std < MIN_PIXEL_STD:
        raise PhotoValidationError(
            "Image appears blank or uniform; please upload a real photo.",
            "blank_image",
        )

    meta = {
        "filename": filename or "upload",
        "format": fmt,
        "width": clean_img.size[0],
        "height": clean_img.size[1],
        "size_bytes": len(raw_bytes),
        "exif_stripped": True,
    }
    return clean_img, meta
