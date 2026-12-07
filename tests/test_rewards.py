import math

import pytest

from detective.rewards import compute_batch_rewards, parse_final_completion, score_completion
from detective.zoom_env import ZoomBox


def test_parse_final_completion_valid():
    text = (
        "<clues>Yellow French rear plate and D-road kilometer marker.</clues>"
        '<guess>{"country": "FR", "lat": 48.8566, "lon": 2.3522}</guess>'
    )
    parsed = parse_final_completion(text)
    assert parsed.format_valid is True
    assert parsed.has_valid_guess is True
    assert parsed.country_iso2 == "FR"
    assert parsed.lat == pytest.approx(48.8566)
    assert parsed.lon == pytest.approx(2.3522)
    assert parsed.error_reason is None


def test_parse_clues_length_boundary():
    short = '<clues>12345678901234</clues><guess>{"country":"CA","lat":43.4,"lon":-80.5}</guess>'
    p_short = parse_final_completion(short)
    assert p_short.has_valid_guess is True
    assert p_short.format_valid is False

    exact = '<clues>123456789012345</clues><guess>{"country":"CA","lat":43.4,"lon":-80.5}</guess>'
    p_exact = parse_final_completion(exact)
    assert p_exact.format_valid is True


@pytest.mark.parametrize(
    "guess_body",
    [
        "not json",
        "[1, 2, 3]",
        '{"country": "", "lat": 10, "lon": 10}',
        '{"country": "US", "lat": true, "lon": 10}',
        '{"country": "US", "lat": NaN, "lon": 10}',
        '{"country": "US", "lat": 91.0, "lon": 10}',
        '{"country": "US", "lat": 10, "lon": -181.0}',
    ],
)
def test_parse_invalid_guess_cases(guess_body):
    text = f"<clues>Valid clue text over 15 characters.</clues><guess>{guess_body}</guess>"
    parsed = parse_final_completion(text)
    assert parsed.has_valid_guess is False
    assert parsed.format_valid is False
    assert parsed.error_reason is not None


def test_score_completion_perfect_and_alias():
    text = (
        "<clues>Red postbox and UK double yellow lines along roadside.</clues>"
        '<guess>{"country": "UK", "lat": 51.5074, "lon": -0.1278}</guess>'
    )
    res = score_completion(text, 51.5074, -0.1278, "GB", zoom_box=ZoomBox(100, 100, 400, 400), used_zoom=True)
    assert res.total == pytest.approx(1.4)
    assert res.r_format == pytest.approx(0.1)
    assert res.r_geo == pytest.approx(1.0)
    assert res.r_fine == pytest.approx(0.15)
    assert res.r_country == pytest.approx(0.15)
    assert res.country_match is True


def test_score_completion_partial_credit_vs_unparseable():
    # Bad zoom box + short clues, but valid guess keeps spatial terms (-0.5 + 1.0 + 0.15 + 0.15 = 0.8)
    partial = '<clues>too short</clues><guess>{"country": "USA", "lat": 40.7, "lon": -74.0}</guess>'
    r_partial = score_completion(partial, 40.7, -74.0, "US", zoom_box=ZoomBox(0, 0, 10, 10), used_zoom=True)
    assert r_partial.r_format == pytest.approx(-0.5)
    assert r_partial.zoom_valid is False
    assert r_partial.total == pytest.approx(0.8)

    # Unparseable guess gives pure -0.5
    bad = "<clues>Valid length clue with broken guess output.</clues><guess>{bad</guess>"
    r_bad = score_completion(bad, 40.7, -74.0, "US")
    assert r_bad.total == pytest.approx(-0.5)
    assert r_bad.distance_km is None


def test_score_completion_distance_decay():
    text = (
        "<clues>Boreal forest and wooden pole reflector in Ontario.</clues>"
        '<guess>{"country": "CA", "lat": 43.4723, "lon": -80.5449}</guess>'
    )
    res = score_completion(text, 43.4723, -80.5449, "US")
    assert res.r_country == pytest.approx(0.0)
    assert res.total == pytest.approx(1.25)


def test_compute_batch_rewards_metrics():
    c1 = '<clues>Plenty of text describing a French village road.</clues><guess>{"country": "FR", "lat": 48.8, "lon": 2.3}</guess>'
    c2 = "<clues>Broken completion</clues>"
    rewards, metrics = compute_batch_rewards(
        [c1, c2],
        [48.8, 35.6],
        [2.3, 139.7],
        ["FR", "JP"],
        zoom_boxes=[ZoomBox(0, 0, 300, 300), None],
        used_zooms=[True, True],
    )
    assert rewards[0] == pytest.approx(1.4)
    assert rewards[1] == pytest.approx(-0.5)
    assert metrics["format_pass_rate"] == pytest.approx(0.5)
    assert metrics["country_acc"] == pytest.approx(0.5)
    assert metrics["zoom_valid_rate"] == pytest.approx(0.5)
    assert math.isclose(metrics["median_km"], 0.0, abs_tol=1e-9)


def test_parse_pick_tag_and_score_rerank_completion():
    from detective.rewards import parse_pick_tag, score_rerank_completion

    assert parse_pick_tag("<clues>Signage matches.</clues><pick>2</pick>")[0] == 2
    assert parse_pick_tag("<pick>6</pick>", max_k=5)[0] is None
    assert parse_pick_tag("no pick")[0] is None

    top5 = [
        {"country_iso2": "US", "lat": 42.33, "lon": -83.05, "confidence": 0.55},
        {"country_iso2": "CA", "lat": 43.47, "lon": -80.54, "confidence": 0.30},
    ]
    # Picking #2 when GT is #2 yields positive score delta + r_format + r_zoom_gain
    r_win = score_rerank_completion(
        "<clues>Ontario highway shield visible on post.</clues><pick>2</pick>",
        gt_lat=43.47,
        gt_lon=-80.54,
        gt_country="CA",
        top5=top5,
        zoom_box=ZoomBox(100, 100, 400, 400),
        used_zoom=True,
    )
    assert r_win.format_valid is True
    assert r_win.country_match is True
    assert r_win.r_geo > 0.0
    assert r_win.r_fine == pytest.approx(0.1)
    assert r_win.total > 0.5

    # Picking #1 gives 0 score_delta + 0.05 format
    r_top1 = score_rerank_completion(
        "<clues>Uncertain street, keeping top candidate.</clues><pick>1</pick>",
        gt_lat=43.47,
        gt_lon=-80.54,
        gt_country="CA",
        top5=top5,
    )
    assert r_top1.r_geo == pytest.approx(0.0)
    assert r_top1.total == pytest.approx(0.05)

    # Missing pick gives -0.5
    r_bad = score_rerank_completion("<clues>No pick tag here.</clues>", 43.47, -80.54, "CA", top5=top5)
    assert r_bad.total == pytest.approx(-0.5)

