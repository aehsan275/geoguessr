import json

from detective.select_samples import is_contested, select_contested_samples


def test_is_contested_rules():
    assert is_contested({"top1_confidence": 0.70, "top5": []}) is True
    assert is_contested(
        {
            "top1_confidence": 0.90,
            "top5": [
                {"country_iso2": "CA", "lat": 43.47, "lon": -80.54},
                {"country_iso2": "US", "lat": 42.33, "lon": -83.05},
            ],
        }
    ) is True
    assert is_contested(
        {
            "top1_confidence": 0.90,
            "top5": [
                {"country_iso2": "CA", "lat": 43.47, "lon": -80.54},
                {"country_iso2": "CA", "lat": 43.55, "lon": -80.40},
            ],
        }
    ) is False


def test_select_contested_samples_caps_per_country(tmp_path):
    in_path = tmp_path / "candidates.jsonl"
    out_path = tmp_path / "selected.jsonl"
    rows = []
    for i in range(6):
        rows.append(
            json.dumps(
                {
                    "id": f"ca_{i}",
                    "true_country_iso2": "CA",
                    "top1_confidence": 0.60,
                    "top5": [],
                }
            )
        )
    rows.append(json.dumps({"id": "jp_0", "true_country_iso2": "JP", "top1_confidence": 0.50, "top5": []}))
    rows.append(
        json.dumps(
            {
                "id": "easy_0",
                "true_country_iso2": "FR",
                "top1_confidence": 0.95,
                "top5": [
                    {"country_iso2": "FR", "lat": 48.85, "lon": 2.35},
                    {"country_iso2": "FR", "lat": 48.86, "lon": 2.36},
                ],
            }
        )
    )
    in_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = select_contested_samples(in_path, out_path, max_samples=5, max_per_country=2, seed=42)
    assert stats["total_input"] == 8
    assert stats["total_contested"] == 7
    assert stats["selected"] == 3  # 2 CA + 1 JP
    assert stats["countries"] == 2


def test_select_contested_samples_hard_frac_mix(tmp_path):
    in_path = tmp_path / "cands.jsonl"
    out_path = tmp_path / "mixed.jsonl"
    rows = []
    for i in range(4):
        rows.append(
            json.dumps(
                {
                    "id": f"hard_{i}",
                    "true_country_iso2": "BR",
                    "pred_country_iso2": "AR",
                    "distance_km": 400.0,
                    "top1_confidence": 0.40,
                    "top5": [],
                }
            )
        )
    for i in range(6):
        rows.append(
            json.dumps(
                {
                    "id": f"easy_{i}",
                    "true_country_iso2": "FR",
                    "pred_country_iso2": "FR",
                    "distance_km": 10.0,
                    "top1_confidence": 0.30,
                    "top5": [],
                }
            )
        )
    in_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = select_contested_samples(in_path, out_path, max_samples=4, max_per_country=10, hard_frac=0.5, seed=7)
    assert stats["selected"] == 4
    assert stats["selected_hard"] == 2
