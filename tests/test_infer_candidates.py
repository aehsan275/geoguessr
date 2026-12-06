import json
from pathlib import Path

from instinct.infer_candidates import parse_args, write_candidates_jsonl


def test_write_candidates_jsonl_and_cli_parse(tmp_path):
    records = [
        {
            "id": "123",
            "true_lat": 43.47,
            "true_lon": -80.54,
            "true_country_iso2": "CA",
            "pred_geocell_id": 1,
            "pred_country_iso2": "CA",
            "pred_lat": 43.48,
            "pred_lon": -80.53,
            "top1_confidence": 0.72,
            "distance_km": 1.37,
            "score_5000": 4996.58,
            "top5": [{"geocell_id": 1, "country_iso2": "CA", "region": "Ontario", "lat": 43.48, "lon": -80.53, "confidence": 0.72}],
        }
    ]
    out_path = tmp_path / "candidates.jsonl"
    write_candidates_jsonl(records, out_path)
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["id"] == "123"
    assert parsed["top5"][0]["country_iso2"] == "CA"

    args = parse_args(["--checkpoint", "best.pt", "--tar", "test_5000.tar", "--batch-size", "32"])
    assert args.checkpoint == Path("best.pt")
    assert args.tar == Path("test_5000.tar")
    assert args.batch_size == 32
