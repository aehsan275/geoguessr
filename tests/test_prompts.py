from detective.prompts import build_turn1_messages, build_turn2_messages, format_candidates_block
from detective.zoom_env import ZoomBox


def test_format_candidates_and_turn_messages():
    top5 = [
        {"country_iso2": "CA", "region": "Ontario", "lat": 43.47, "lon": -80.54, "confidence": 0.621},
        {"country_iso2": "US", "region": "Michigan", "lat": 42.33, "lon": -83.05, "confidence": 0.215},
    ]
    block = format_candidates_block(top5)
    assert "#1 CA (Ontario): (43.47, -80.54) — 62.1%" in block
    assert "#2 US (Michigan)" in block

    base_msgs = build_turn1_messages(top5=None, allow_zoom=False)
    assert "<zoom>" not in base_msgs[1]["content"][1]["text"]
    assert base_msgs[1]["content"][0] == {"type": "image"}

    t1 = build_turn1_messages(top5=top5, allow_zoom=True)
    assert "<zoom>" in t1[1]["content"][1]["text"]
    assert "CA (Ontario)" in t1[1]["content"][1]["text"]

    t2 = build_turn2_messages(t1, "<zoom>[100, 200, 300, 400]</zoom>", ZoomBox(100, 200, 300, 400))
    assert len(t2) == 4
    assert t2[2]["role"] == "assistant"
    assert t2[3]["content"][0] == {"type": "image"}
    assert "[100, 200, 300, 400]" in t2[3]["content"][1]["text"]
