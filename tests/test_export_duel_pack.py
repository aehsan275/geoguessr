import json
from pathlib import Path

from eval.export_duel_pack import build_duel_pack, export_duel_pack


def test_build_duel_pack_summary_and_hardest():
    preds = [
        {"id": "a", "distance_km": 10.0, "score_5000": 4975.0, "pred_country_iso2": "PT", "gt_country_iso2": "PT"},
        {"id": "b", "distance_km": 1200.0, "score_5000": 2744.0, "pred_country_iso2": "BR", "gt_country_iso2": "AR"},
        {"id": "c", "distance_km": 200.0, "score_5000": 4524.0, "pred_country_iso2": "US", "gt_country_iso2": "US"},
    ]
    pack = build_duel_pack(preds, top_hardest=2)
    assert pack["summary"]["count"] == 3
    assert pack["summary"]["median_km"] == 200.0
    assert pack["summary"]["country_acc"] == 0.6667
    assert [m["id"] for m in pack["hardest_misses"]] == ["b", "c"]


def test_export_duel_pack_roundtrip(tmp_path: Path):
    in_path = tmp_path / "preds.json"
    out_path = tmp_path / "duel_pack.json"
    in_path.write_text(
        json.dumps({"predictions": [{"id": "x", "distance_km": 50.0, "score_5000": 4876.0}]}),
        encoding="utf-8",
    )
    pack = export_duel_pack(in_path, out_path, top_hardest=5)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["count"] == 1
    assert pack["hardest_misses"][0]["id"] == "x"
