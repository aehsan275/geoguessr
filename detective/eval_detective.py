import argparse
import json
from pathlib import Path
import time

from common.geo import geoguessr_score, haversine_km
from data.dataset import iter_tar_samples
from detective.rewards import parse_final_completion
from detective.rollout import compute_detective_metrics, run_two_turn_rollout
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from instinct.infer_candidates import write_candidates_jsonl

DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def load_candidates_map(path: Path | None) -> dict[str, dict]:
    """Load Stage 1 candidate JSONL keyed by string sample `id`."""
    if path is None:
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["id"])] = rec
    return out


def should_skip_detective(cand: dict | None, gate_conf: float | None) -> bool:
    """Return True if Instinct confidence meets `gate_conf` and needs no VLM call."""
    if gate_conf is None or cand is None:
        return False
    return float(cand.get("top1_confidence", 0.0)) >= float(gate_conf)


def build_gated_record(meta: dict, cand: dict) -> dict:
    """Emit a pass-through record keeping Stage 1 Instinct #1 when gated."""
    t_lat, t_lon = float(meta["latitude"]), float(meta["longitude"])
    p_lat, p_lon = float(cand["pred_lat"]), float(cand["pred_lon"])
    dist_km = haversine_km(p_lat, p_lon, t_lat, t_lon)
    score = geoguessr_score(dist_km)
    return {
        "id": str(meta["id"]),
        "true_lat": round(t_lat, 5),
        "true_lon": round(t_lon, 5),
        "true_country_iso2": str(meta["country_iso2"]),
        "pred_lat": round(p_lat, 5),
        "pred_lon": round(p_lon, 5),
        "pred_country_iso2": str(cand["pred_country_iso2"]),
        "distance_km": round(dist_km, 2),
        "score_5000": round(score, 2),
        "instinct_distance_km": cand.get("distance_km"),
        "instinct_score_5000": cand.get("score_5000"),
        "used_zoom": False,
        "zoom_valid": True,
        "zoom_box": None,
        "format_valid": True,
        "gated": True,
        "clues": "Passed through Stage 1 Instinct (above confidence gate).",
    }


def resolve_prediction(rollout_res: dict, meta: dict, cand: dict | None) -> dict:
    """Parse Detective completion, falling back cleanly to Instinct #1 if unparseable."""
    t_lat, t_lon = float(meta["latitude"]), float(meta["longitude"])
    parsed = parse_final_completion(rollout_res["final_text"])

    if parsed.has_valid_guess:
        p_lat = float(parsed.lat)
        p_lon = float(parsed.lon)
        p_country = parsed.country_iso2 or parsed.country_raw or "XX"
        format_valid = bool(parsed.format_valid and rollout_res["zoom_valid"])
        clues = parsed.clues or ""
    elif cand is not None:
        p_lat = float(cand["pred_lat"])
        p_lon = float(cand["pred_lon"])
        p_country = str(cand["pred_country_iso2"])
        format_valid = False
        clues = ""
    else:
        p_lat, p_lon, p_country = 0.0, 0.0, "XX"
        format_valid = False
        clues = ""

    dist_km = haversine_km(p_lat, p_lon, t_lat, t_lon)
    return {
        "id": str(meta["id"]),
        "true_lat": round(t_lat, 5),
        "true_lon": round(t_lon, 5),
        "true_country_iso2": str(meta["country_iso2"]),
        "pred_lat": round(p_lat, 5),
        "pred_lon": round(p_lon, 5),
        "pred_country_iso2": p_country,
        "distance_km": round(dist_km, 2),
        "score_5000": round(geoguessr_score(dist_km), 2),
        "instinct_distance_km": cand.get("distance_km") if cand else None,
        "instinct_score_5000": cand.get("score_5000") if cand else None,
        "used_zoom": bool(rollout_res["used_zoom"]),
        "zoom_valid": bool(rollout_res["zoom_valid"]),
        "zoom_box": rollout_res["zoom_box"],
        "format_valid": format_valid,
        "gated": False,
        "clues": clues,
    }


def load_vlm(model_id: str, adapter_dir: Path | None = None):
    """Load `Qwen3-VL` processor + bf16 model (with optional PEFT LoRA adapter)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, processor


def make_generate_fn(model, processor, max_new_tokens: int = 192, do_sample: bool = False, temperature: float = 0.7):
    """Build a `(messages, images) -> reply_str` callable for `run_two_turn_rollout`."""
    import torch

    def _generate(messages: list[dict], images: list) -> str:
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=images, padding=True, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        trimmed = out_ids[0, inputs["input_ids"].shape[1] :]
        return processor.decode(trimmed, skip_special_tokens=True).strip()

    return _generate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 Qwen3-VL Detective on packed shards.")
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--mode", choices=("base", "hybrid"), default="hybrid")
    parser.add_argument("--model-id", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--gate-conf", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--out-predictions", type=Path, default=None)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=10.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    watchdog = BudgetWatchdog(
        hourly_usd=args.hourly_usd,
        prior_spend_cad=args.prior_spend_cad,
        hard_cap_cad=args.hard_cap_cad,
        run_cap_cad=args.run_cap_cad,
    )
    tar_paths = sorted(args.tar.glob("*.tar")) if args.tar.is_dir() else [args.tar]
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found at {args.tar}")

    cand_map = load_candidates_map(args.candidates) if args.mode == "hybrid" else {}
    model, processor = load_vlm(args.model_id, adapter_dir=args.adapter)
    gen_fn = make_generate_fn(model, processor, max_new_tokens=args.max_new_tokens, do_sample=False)

    records: list[dict] = []
    t0 = time.perf_counter()
    try:
        for i, (img, meta) in enumerate(iter_tar_samples(tar_paths)):
            if args.max_samples > 0 and i >= args.max_samples:
                break
            cand = cand_map.get(str(meta["id"]))
            if args.mode == "hybrid" and should_skip_detective(cand, args.gate_conf):
                records.append(build_gated_record(meta, cand))
            else:
                top5 = cand["top5"] if (args.mode == "hybrid" and cand is not None) else None
                rollout_res = run_two_turn_rollout(img, top5=top5, generate_fn=gen_fn, allow_zoom=(args.mode == "hybrid"))
                records.append(resolve_prediction(rollout_res, meta, cand))
            if (i + 1) % 10 == 0:
                watchdog.check_or_abort()
                print(f"[{args.mode}] {i + 1} samples elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    except BudgetExceededError as exc:
        print(f"ABORTED EVAL: {exc}")
        raise SystemExit(42)

    metrics = compute_detective_metrics(records)
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.out_predictions is not None:
        write_candidates_jsonl(records, args.out_predictions)
    print(f"Detective eval ({args.mode}): {metrics}")


if __name__ == "__main__":
    main()
