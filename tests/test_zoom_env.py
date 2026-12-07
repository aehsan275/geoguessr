from PIL import Image, ImageDraw
import pytest

from detective.zoom_env import (
    ZoomBox,
    crop_native_resolution,
    parse_zoom_tag,
    resize_turn1_view,
    validate_zoom_box,
)


def test_parse_zoom_tag_valid_and_absent():
    assert parse_zoom_tag("<clues>no zoom needed</clues>") == (None, None)

    box, err = parse_zoom_tag("Look closer <zoom> [100, 200, 500, 600] </zoom>")
    assert err is None
    assert box == ZoomBox(100.0, 200.0, 500.0, 600.0)
    assert box.area_fraction == pytest.approx(0.16)


@pytest.mark.parametrize(
    "text",
    [
        "<zoom>[100, 200]</zoom>",
        "<zoom>[100, 200, 300, true]</zoom>",
        "<zoom>[100, 200, NaN, 400]</zoom>",
        "<zoom>not json</zoom>",
        "<zoom>[0, 0, 200, 200]</zoom><zoom>[10, 10, 300, 300]</zoom>",
    ],
)
def test_parse_zoom_tag_invalid(text):
    box, err = parse_zoom_tag(text)
    assert box is None
    assert err is not None


@pytest.mark.parametrize(
    "box,expected",
    [
        (ZoomBox(0, 0, 40, 50), False),     # 0.20% < 0.25%
        (ZoomBox(0, 0, 50, 50), True),      # exact 0.25%
        (ZoomBox(0, 0, 500, 800), True),     # exact 40.0%
        (ZoomBox(0, 0, 500, 802), False),    # 40.1% > 40.0%
        (ZoomBox(500, 100, 400, 500), False),
        (ZoomBox(-10, 0, 300, 300), False),
        (ZoomBox(0, 0, 1001, 200), False),
    ],
)
def test_validate_zoom_box_bounds(box, expected):
    ok, _ = validate_zoom_box(box)
    assert ok is expected


def test_crop_native_resolution_uses_full_pixels():
    img = Image.new("RGB", (2000, 1000), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Paint a bright green marker inside x=[1000, 1400], y=[200, 500] -> normalized [500, 200, 700, 500]
    draw.rectangle([1000, 200, 1399, 499], fill=(0, 255, 0))

    crop = crop_native_resolution(img, ZoomBox(500, 200, 700, 500))
    assert crop.size == (400, 300)
    assert crop.getpixel((0, 0)) == (0, 255, 0)
    assert crop.getpixel((399, 299)) == (0, 255, 0)


def test_crop_enforces_min_px_and_resize_preserves_aspect():
    tiny = Image.new("RGB", (100, 80), color=(10, 20, 30))
    crop = crop_native_resolution(tiny, ZoomBox(490, 490, 510, 510), min_px=32)
    assert crop.size == (32, 32)

    wide = Image.new("RGB", (2240, 1120))
    view = resize_turn1_view(wide, max_side=560)
    assert view.size == (560, 280)

    small = Image.new("RGB", (400, 300))
    assert resize_turn1_view(small, max_side=560).size == (400, 300)


def test_find_salient_zoom_box_selects_high_gradient_quadrant():
    from detective.zoom_env import find_salient_zoom_box

    img = Image.new("RGB", (1000, 1000), color=(128, 128, 128))
    draw = ImageDraw.Draw(img)
    # Paint high-contrast stripes in bottom-right window [650, 650, 950, 950]
    for x in range(660, 940, 8):
        draw.line([(x, 660), (x, 940)], fill=(255, 255, 255), width=3)
    box = find_salient_zoom_box(img)
    assert box == ZoomBox(650, 650, 950, 950)
    ok, _ = validate_zoom_box(box)
    assert ok is True

