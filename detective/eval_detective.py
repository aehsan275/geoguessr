import argparse
import json
from pathlib import Path
import time

from common.geo import geoguessr_score, haversine_km
from data.dataset import iter_tar_samples
from detective.rewards import CLUES_TAG_RE, parse_final_completion, parse_pick_tag
from detective.rollout import compute_detective_metrics, run_two_turn_rollout_batch
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog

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


def resolve_prediction(rollout_res: dict, meta: dict, cand: dict | None, rerank: bool = False) -> dict:
    """Parse Detective completion, falling back cleanly to Instinct #1 if unparseable."""
    t_lat, t_lon = float(meta["latitude"]), float(meta["longitude"])
    if rerank and cand is not None and cand.get("top5"):
        top5 = cand["top5"]
        pick_k, _ = parse_pick_tag(rollout_res["final_text"], max_k=len(top5))
        clues_matches = CLUES_TAG_RE.findall(rollout_res["final_text"] or "")
        clues = clues_matches[-1].strip() if clues_matches else ""
        if pick_k is not None:
            chosen = top5[pick_k - 1]
            p_lat = float(chosen["lat"])
            p_lon = float(chosen["lon"])
            p_country = str(chosen.get("country_iso2", "XX"))
            format_valid = bool(clues_matches and len(clues) >= 15 and rollout_res["zoom_valid"])
        else:
            p_lat = float(cand["pred_lat"])
            p_lon = float(cand["pred_lon"])
            p_country = str(cand["pred_country_iso2"])
            format_valid = False
            clues = ""
    else:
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
    """Load `Qwen3-VL` processor + bf16 SDPA model (with optional PEFT LoRA adapter)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    load_kwargs = {
        "dtype": dtype,
        "attn_implementation": "sdpa" if device == "cuda" else "eager",
        "use_kernels": False,
    }
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).to(device)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    print(
        f"Loaded HF VLM: device={model.device} dtype={model.dtype} "
        f"attn={getattr(model.config, '_attn_implementation', '?')}",
        flush=True,
    )
    return model, processor


def load_vllm_engine(model_id: str, adapter_dir: Path | None = None):
    """Load vLLM offline engine + HF processor for fast batched Qwen3-VL inference."""
    from transformers import AutoProcessor
    from vllm import LLM

    processor = AutoProcessor.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        enable_lora=(adapter_dir is not None),
        max_lora_rank=64,
    )
    return llm, processor


def make_vllm_batch_generate_fn(
    llm,
    processor,
    adapter_dir: Path | None = None,
    max_new_tokens: int = 192,
    do_sample: bool = False,
    temperature: float = 0.7,
):
    """Build a vLLM batched `(messages_batch, images_batch) -> list[str]` callable."""
    from vllm import SamplingParams

    lora_req = None
    if adapter_dir is not None:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("detective_lora", 1, str(adapter_dir))

    params = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=temperature if do_sample else 0.0,
    )

    def _generate_batch(messages_batch: list[list[dict]], images_batch: list[list]) -> list[str]:
        if not messages_batch:
            return []
        requests = []
        for msgs, imgs in zip(messages_batch, images_batch):
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            mm_img = imgs[0] if len(imgs) == 1 else imgs
            requests.append({"prompt": prompt, "multi_modal_data": {"image": mm_img}})
        outputs = llm.generate(requests, sampling_params=params, lora_request=lora_req, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outputs]

    return _generate_batch


def make_batch_generate_fn(
    model,
    processor,
    max_new_tokens: int = 160,
    do_sample: bool = False,
    temperature: float = 0.7,
):
    """Build a left-padded batched `(messages_batch, images_batch) -> list[str]` callable."""
    import torch

    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    def _generate_batch(messages_batch: list[list[dict]], images_batch: list[list]) -> list[str]:
        if not messages_batch:
            return []
        prompts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
        flat_images = [im for imgs in images_batch for im in imgs]
        inputs = processor(text=prompts, images=flat_images, padding=True, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample, "use_cache": True}
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        trimmed = out_ids[:, inputs["input_ids"].shape[1] :]
        return [s.strip() for s in processor.batch_decode(trimmed, skip_special_tokens=True)]

    return _generate_batch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 Qwen3-VL Detective on packed shards.")
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--mode", choices=("base", "hybrid", "rerank"), default="hybrid")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--model-id", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--gate-conf", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=160)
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

    use_cands = args.mode in ("hybrid", "rerank")
    cand_map = load_candidates_map(args.candidates) if use_cands else {}
    if args.backend == "vllm":
        llm, processor = load_vllm_engine(args.model_id, adapter_dir=args.adapter)
        gen_batch_fn = make_vllm_batch_generate_fn(
            llm,
            processor,
            adapter_dir=args.adapter,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    else:
        model, processor = load_vlm(args.model_id, adapter_dir=args.adapter)
        gen_batch_fn = make_batch_generate_fn(model, processor, max_new_tokens=args.max_new_tokens, do_sample=False)

    pred_file = None
    if args.out_predictions is not None:
        args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
        pred_file = args.out_predictions.open("w", encoding="utf-8")

    records: list[dict] = []
    batch: list[tuple[object, dict, dict | None]] = []
    logged_sample = False
    t0 = time.perf_counter()

    def _emit_records(new_recs: list[dict]) -> None:
        records.extend(new_recs)
        if pred_file is not None:
            for r in new_recs:
                pred_file.write(json.dumps(r) + "\n")
            pred_file.flush()

    def _flush_batch() -> None:
        nonlocal logged_sample
        if not batch:
            return
        imgs = [b[0] for b in batch]
        top5s = [b[2]["top5"] if (use_cands and b[2] is not None) else None for b in batch]
        rollouts = run_two_turn_rollout_batch(
            imgs,
            top5s,
            gen_batch_fn,
            allow_zoom=use_cands,
            rerank=(args.mode == "rerank"),
        )
        if not logged_sample and rollouts:
            snippet = rollouts[0]["final_text"].replace("\n", " ")[:160]
            print(f"[{args.mode}] sample reply: {snippet}", flush=True)
            logged_sample = True
        new_recs = [resolve_prediction(ro, b[1], b[2], rerank=(args.mode == "rerank")) for ro, b in zip(rollouts, batch)]
        batch.clear()
        _emit_records(new_recs)
        elapsed = time.perf_counter() - t0
        print(f"[{args.mode}] {len(records)} samples elapsed={elapsed:.1f}s ({len(records) / max(elapsed, 1e-6):.2f} samp/s)", flush=True)
        watchdog.check_or_abort()

    try:
        for i, (img, meta) in enumerate(iter_tar_samples(tar_paths)):
            if args.max_samples > 0 and i >= args.max_samples:
                break
            cand = cand_map.get(str(meta["id"]))
            if use_cands and should_skip_detective(cand, args.gate_conf):
                _emit_records([build_gated_record(meta, cand)])
            else:
                batch.append((img, meta, cand))
                if len(batch) >= max(1, args.batch_size):
                    _flush_batch()
        _flush_batch()
    except BudgetExceededError as exc:
        print(f"ABORTED EVAL: {exc}")
        if pred_file is not None:
            pred_file.close()
        raise SystemExit(42)
    finally:
        if pred_file is not None and not pred_file.closed:
            pred_file.close()

    metrics = compute_detective_metrics(records)
    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.out_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Detective eval ({args.mode}): {metrics}")


if __name__ == "__main__":
    main()
