import numpy as np
from PIL import Image, ImageDraw

from data.transforms import SIGLIP_IMAGE_SIZE, transform_image


def _left_red_right_blue(size=(800, 600)) -> Image.Image:
    img = Image.new("RGB", size, (0, 0, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size[0] // 2 - 1, size[1] - 1], fill=(255, 0, 0))
    return img


def test_eval_transform_shape_range_and_determinism():
    img = _left_red_right_blue()
    a = transform_image(img, train=False)
    b = transform_image(img, train=False)
    assert a.shape == (3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE)
    assert a.dtype == np.float32
    assert a.min() >= -1.0 and a.max() <= 1.0
    assert np.array_equal(a, b)


def test_train_transform_no_horizontal_flip_and_seeded():
    img = _left_red_right_blue((600, 600))
    a = transform_image(img, train=True, rng=np.random.default_rng(7))
    b = transform_image(img, train=True, rng=np.random.default_rng(7))
    assert np.array_equal(a, b)

    # Leftmost column must remain redder than rightmost column across crops (never flipped)
    for seed in range(10):
        out = transform_image(img, train=True, rng=np.random.default_rng(seed))
        left_red_minus_blue = float((out[0, :, 0] - out[2, :, 0]).mean())
        right_blue_minus_red = float((out[2, :, -1] - out[0, :, -1]).mean())
        assert left_red_minus_blue >= 0.0 or right_blue_minus_red >= 0.0
        # Never inverted: left never strongly blue while right is strongly red
        assert not (left_red_minus_blue < -0.5 and right_blue_minus_red < -0.5)
