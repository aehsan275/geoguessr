from PIL import Image
import pytest

from detective.rollout import compute_detective_metrics, run_two_turn_rollout, run_two_turn_rollout_batch


def test_run_two_turn_rollout_direct_and_zoom():
    img = Image.new("RGB", (1200, 800), (100, 120, 140))

    # Direct guess (no zoom)
    direct = run_two_turn_rollout(
        img,
        top5=None,
        generate_fn=lambda msgs, imgs: '<clues>Right-hand traffic, dry pine forest.</clues><guess>{"country": "CA", "lat": 43.47, "lon": -80.54}</guess>',
        allow_zoom=True,
    )
    assert direct["used_zoom"] is False
    assert direct["turn2"] is None
    assert len(direct["final_images"]) == 1

    # 2-turn zoom path
    calls = []

    def fake_gen(msgs, imgs):
        calls.append((len(msgs), len(imgs), imgs[-1].size))
        if len(calls) == 1:
            return "<zoom>[100, 200, 400, 500]</zoom>"
        return '<clues>Readable Waterloo street sign on crop.</clues><guess>{"country": "CA", "lat": 43.47, "lon": -80.54}</guess>'

    zoomed = run_two_turn_rollout(
        img,
        top5=[{"country_iso2": "CA", "region": "Ontario", "lat": 43.47, "lon": -80.54, "confidence": 0.6}],
        generate_fn=fake_gen,
        allow_zoom=True,
    )
    assert zoomed["used_zoom"] is True
    assert zoomed["zoom_valid"] is True
    assert zoomed["zoom_box"] == [100.0, 200.0, 400.0, 500.0]
    assert len(calls) == 2
    # Turn 2 crop uses native 1200x800 pixels: (300/1000*1200, 300/1000*800) = (360, 240)
    assert calls[1] == (4, 2, (360, 240))


def test_run_two_turn_rollout_batch_mixed_direct_and_zoom():
    imgs = [Image.new("RGB", (1200, 800), (i * 40, 120, 140)) for i in range(3)]
    batch_sizes: list[int] = []

    def fake_gen_batch(msgs_batch, imgs_batch):
        batch_sizes.append(len(msgs_batch))
        if len(batch_sizes) == 1:
            assert len(msgs_batch) == 3
            return [
                '<clues>Direct.</clues><guess>{"country": "CA", "lat": 43.47, "lon": -80.54}</guess>',
                "<zoom>[100, 200, 400, 500]</zoom>",
                "<zoom>[0, 0, 10, 10]</zoom>",  # invalid (< 2% area)
            ]
        assert len(msgs_batch) == 1
        assert len(imgs_batch[0]) == 2
        assert imgs_batch[0][1].size == (360, 240)
        return ['<clues>Zoomed.</clues><guess>{"country": "JP", "lat": 35.68, "lon": 139.76}</guess>']

    res = run_two_turn_rollout_batch(imgs, [None, None, None], fake_gen_batch, allow_zoom=True)
    assert batch_sizes == [3, 1]
    assert [r["used_zoom"] for r in res] == [False, True, True]
    assert [r["zoom_valid"] for r in res] == [True, True, False]
    assert res[1]["turn2"] is not None
    assert res[2]["turn2"] is None


def test_compute_detective_metrics_zoom_flip_rate():
    records = [
        {
            "true_lat": 43.47,
            "true_lon": -80.54,
            "true_country_iso2": "CA",
            "pred_lat": 43.47,
            "pred_lon": -80.54,
            "pred_country_iso2": "CA",
            "used_zoom": True,
            "zoom_valid": True,
            "format_valid": True,
            "distance_km": 0.0,
            "score_5000": 5000.0,
            "instinct_distance_km": 50.0,
            "instinct_score_5000": 4876.0,
        },
        {
            "true_lat": 35.68,
            "true_lon": 139.76,
            "true_country_iso2": "JP",
            "pred_lat": 35.68,
            "pred_lon": 139.76,
            "pred_country_iso2": "JP",
            "used_zoom": False,
            "zoom_valid": True,
            "format_valid": True,
            "distance_km": 0.0,
            "score_5000": 5000.0,
            "instinct_distance_km": 0.0,
            "instinct_score_5000": 5000.0,
        },
    ]
    m = compute_detective_metrics(records)
    assert m["count"] == 2
    assert m["zoom_rate"] == 0.5
    assert m["zoom_valid_rate"] == 1.0
    assert m["zoom_flip_rate"] == 1.0
    assert m["mean_delta_score_vs_instinct"] == pytest.approx(62.0, abs=0.1)


def test_rerank_rollout_uses_pick_prompts():
    from detective.rollout import run_two_turn_rollout

    img = Image.new("RGB", (1000, 800), color=(20, 40, 60))
    top5 = [
        {"country_iso2": "US", "region": "MI", "lat": 42.3, "lon": -83.0, "confidence": 0.6},
        {"country_iso2": "CA", "region": "ON", "lat": 43.4, "lon": -80.5, "confidence": 0.3},
    ]
    calls = []

    def fake_gen(msgs, imgs):
        calls.append((msgs, len(imgs)))
        if len(calls) == 1:
            return "<zoom>[50, 50, 350, 350]</zoom>"
        return "<clues>Ontario highway shield and bilingual sign.</clues><pick>2</pick>"

    res = run_two_turn_rollout(img, top5, fake_gen, allow_zoom=True, rerank=True)
    assert res["used_zoom"] is True
    assert res["zoom_valid"] is True
    assert "<pick>2</pick>" in res["final_text"]
    assert "<pick>" in calls[0][0][1]["content"][1]["text"]
    assert "<pick>" in calls[1][0][3]["content"][1]["text"]
