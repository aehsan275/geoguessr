import pytest

from detective.zoom_env import ZoomBox, parse_zoom_tag, validate_zoom_box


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
        (ZoomBox(0, 0, 100, 190), False),    # 1.9% < 2.0%
        (ZoomBox(0, 0, 100, 200), True),     # exact 2.0%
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
