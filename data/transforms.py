import math

import numpy as np
from PIL import Image, ImageEnhance

SIGLIP_IMAGE_SIZE = 384
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


def random_resized_crop(
    img: Image.Image,
    size: int = SIGLIP_IMAGE_SIZE,
    scale: tuple[float, float] = (0.65, 1.0),
    ratio: tuple[float, float] = (0.75, 1.5),
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Crop a random region with aspect jitter and resize without flipping."""
    rng = rng or np.random.default_rng()
    w, h = img.size
    area = w * h
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))

    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        crop_w = int(round(math.sqrt(target_area * aspect)))
        crop_h = int(round(math.sqrt(target_area / aspect)))
        if 0 < crop_w <= w and 0 < crop_h <= h:
            top = int(rng.integers(0, h - crop_h + 1))
            left = int(rng.integers(0, w - crop_w + 1))
            return img.crop((left, top, left + crop_w, top + crop_h)).resize(
                (size, size), Image.Resampling.BICUBIC
            )

    return center_crop_resize(img, size=size)


def color_jitter(
    img: Image.Image,
    brightness: float = 0.25,
    contrast: float = 0.25,
    saturation: float = 0.25,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Apply brightness, contrast, and saturation jitter in random order."""
    rng = rng or np.random.default_rng()
    enhancers = [
        (ImageEnhance.Brightness, brightness),
        (ImageEnhance.Contrast, contrast),
        (ImageEnhance.Color, saturation),
    ]
    for idx in rng.permutation(len(enhancers)):
        cls, mag = enhancers[int(idx)]
        if mag > 0.0:
            factor = float(rng.uniform(max(0.0, 1.0 - mag), 1.0 + mag))
            img = cls(img).enhance(factor)
    return img


def center_crop_resize(img: Image.Image, size: int = SIGLIP_IMAGE_SIZE) -> Image.Image:
    """Resize preserving aspect ratio so short side equals `size`, then center crop."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size {(w, h)}")
    scale = size / float(min(w, h))
    new_w, new_h = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return resized.crop((left, top, left + size, top + size))


def pil_to_siglip_array(img: Image.Image) -> np.ndarray:
    """Convert RGB PIL image to float32 CHW array normalized to [-1, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(SIGLIP_MEAN, dtype=np.float32)
    std = np.array(SIGLIP_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)


def transform_image(
    img: Image.Image,
    train: bool = True,
    size: int = SIGLIP_IMAGE_SIZE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SigLIP train or eval preprocessing without horizontal flips."""
    rgb = img.convert("RGB")
    if train:
        rng = rng or np.random.default_rng()
        rgb = random_resized_crop(rgb, size=size, rng=rng)
        rgb = color_jitter(rgb, rng=rng)
    else:
        rgb = center_crop_resize(rgb, size=size)
    return pil_to_siglip_array(rgb)
