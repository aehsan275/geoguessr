import argparse
import json
from pathlib import Path
import time

from common.geo import geoguessr_score, haversine_km
from data.dataset import iter_tar_samples
from detective.eval_detective import DEFAULT_VLM_MODEL, load_candidates_map
from detective.prompts import build_rerank_turn1_messages, build_rerank_turn2_messages
from detective.train_grpo import _completion_token_logprobs, _load_trainable_lora, _sync_dir_to_gcs
from detective.zoom_env import crop_native_resolution, find_salient_zoom_box, resize_turn1_view
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from infra.gcs import upload_file
from instinct.train_instinct import append_jsonl, cosine_lr_multiplier


def find_oracle_pick(top5: list[dict], gt_lat: float, gt_lon: float) -> tuple[int, float, float]:
    """Return 1-indexed best candidate (1..len(top5)), its GeoGuessr score, and #1's score."""
    if not top5:
        raise ValueError("top5 cannot be empty")
    scores = [
        geoguessr_score(haversine_km(float(c["lat"]), float(c["lon"]), float(gt_lat), float(gt_lon)))
        for c in top5
    ]
    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    return best_idx + 1, float(scores[best_idx]), float(scores[0])


def build_sft_example(image, meta: dict, cand: dict, force_zoom: bool | None = None) -> dict:
    """Construct a 1- or 2-turn Top-5 reranking SFT example from OOF Instinct candidates."""
    top5 = cand["top5"]
    best_k, best_score, top1_score = find_oracle_pick(top5, float(meta["latitude"]), float(meta["longitude"]))
    chosen = top5[best_k - 1]
    loc_label = chosen.get("region") or chosen.get("country_iso2") or "this region"
    cc = chosen.get("country_iso2") or "XX"
    clue = (
        f"Road markings, signage, and surroundings align best with candidate #{best_k} "
        f"in {loc_label} ({cc})."
    )
    final_reply = f"<clues>{clue}</clues>\n<pick>{best_k}</pick>"

    if force_zoom is None:
        use_zoom = (best_k != 1) or (float(cand.get("top1_confidence", 1.0)) < 0.55)
    else:
        use_zoom = bool(force_zoom)

    t1_img = resize_turn1_view(image)
    t1_msgs = build_rerank_turn1_messages(top5=top5, allow_zoom=True)
    if use_zoom:
        box = find_salient_zoom_box(image)
        crop_img = crop_native_resolution(image, box)
        t1_reply = f"<zoom>[{box.x1}, {box.y1}, {box.x2}, {box.y2}]</zoom>"
        t2_msgs = build_rerank_turn2_messages(t1_msgs, t1_reply, box)
        turns = [
            (t1_msgs, [t1_img], t1_reply),
            (t2_msgs, [t1_img, crop_img], final_reply),
        ]
    else:
        turns = [(t1_msgs, [t1_img], final_reply)]

    return {
        "turns": turns,
        "best_k": best_k,
        "best_score": best_score,
        "top1_score": top1_score,
        "used_zoom": use_zoom,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT warm-start Stage 2 Qwen3-VL Detective for Top-5 reranking + zoom.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards_oof"))
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/detective_sft"))
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--model-id", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=15.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    return parser.parse_args(argv)


def train_sft(args: argparse.Namespace) -> dict:
    """Run LoRA SFT warm-start on OOF Top-5 reranking + salient zoom trajectories."""
    import torch

    watchdog = BudgetWatchdog(
        hourly_usd=args.hourly_usd,
        prior_spend_cad=args.prior_spend_cad,
        hard_cap_cad=args.hard_cap_cad,
        run_cap_cad=args.run_cap_cad,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "sft_log.jsonl"
    summary_path = args.out_dir / "sft_summary.json"
    adapter_dir = args.out_dir / "adapter"

    torch.manual_seed(args.seed)
    model, processor, optimizer = _load_trainable_lora(args.model_id, args.resume_adapter, args.lora_r, args.lr)
    cand_map = load_candidates_map(args.candidates)
    tar_paths = sorted(args.shards_dir.glob("*.tar"))
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found in {args.shards_dir}")

    total_samples = args.max_samples if args.max_samples > 0 else len(cand_map)
    total_opt_steps = max(1, (max(1, total_samples) * max(1, args.epochs)) // max(1, args.grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    samples_seen = 0
    opt_step = 0
    accum_loss = 0.0
    accum_count = 0
    loss_hist: list[float] = []
    aborted = False

    def _on_abort() -> None:
        model.save_pretrained(adapter_dir)
        _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
        upload_file(log_path, args.gcs_out)

    try:
        for epoch in range(args.epochs):
            for img, meta in iter_tar_samples(tar_paths, shuffle_shards=True, shuffle_buffer=256, seed=args.seed + epoch):
                cand = cand_map.get(str(meta["id"]))
                if cand is None or not cand.get("top5"):
                    continue
                ex = build_sft_example(img, meta, cand)
                n_turns = len(ex["turns"])
                sample_loss_val = 0.0
                for msgs, imgs, reply in ex["turns"]:
                    lp = _completion_token_logprobs(model, processor, msgs, imgs, reply)
                    turn_loss = -lp.mean()
                    sample_loss_val += float(turn_loss.detach()) / n_turns
                    (turn_loss / (n_turns * max(1, args.grad_accum))).backward()

                samples_seen += 1
                accum_loss += sample_loss_val
                accum_count += 1

                if accum_count >= max(1, args.grad_accum):
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    mult = cosine_lr_multiplier(opt_step, total_opt_steps, warmup_steps, min_lr_ratio=0.1)
                    for pg in optimizer.param_groups:
                        pg["lr"] = args.lr * mult
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    mean_loss = accum_loss / accum_count
                    loss_hist.append(mean_loss)
                    accum_loss = 0.0
                    accum_count = 0

                    append_jsonl(
                        log_path,
                        {
                            "opt_step": opt_step,
                            "samples": samples_seen,
                            "loss": round(mean_loss, 5),
                            "grad_norm": round(grad_norm, 4),
                            "lr": round(args.lr * mult, 8),
                        },
                    )
                    if opt_step == 1 or opt_step % 10 == 0:
                        print(
                            f"[sft] step={opt_step}/{total_opt_steps} samples={samples_seen} "
                            f"loss={mean_loss:.4f} grad={grad_norm:.3f} elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
                    if opt_step % 20 == 0:
                        watchdog.check_or_abort(on_abort=_on_abort)
                    if args.save_every > 0 and opt_step % args.save_every == 0:
                        model.save_pretrained(adapter_dir)
                        _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
                        upload_file(log_path, args.gcs_out)

                if args.max_samples > 0 and samples_seen >= args.max_samples:
                    break
            if args.max_samples > 0 and samples_seen >= args.max_samples:
                break

        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            loss_hist.append(accum_loss / accum_count)
    except BudgetExceededError as exc:
        aborted = True
        print(f"ABORTED SFT: {exc}")

    model.save_pretrained(adapter_dir)
    _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)

    summary = {
        "samples": samples_seen,
        "opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean_loss_last20": round(sum(loss_hist[-20:]) / max(1, len(loss_hist[-20:])), 4),
        "est_run_cad": round(watchdog.run_spend_cad(), 4),
        "aborted_for_budget": aborted,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    upload_file(summary_path, args.gcs_out)
    upload_file(log_path, args.gcs_out)
    if aborted:
        raise SystemExit(42)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = train_sft(args)
    print(f"SFT complete: {summary}")


if __name__ == "__main__":
    main()
