import argparse
import json
import math
from pathlib import Path
import time

from data.dataset import iter_tar_samples
from detective.eval_detective import DEFAULT_VLM_MODEL, load_candidates_map, make_batch_generate_fn
from detective.prompts import build_turn1_messages
from detective.rewards import score_completion
from detective.rollout import run_two_turn_rollout_batch
from infra.budget import HARD_CAP_CAD, BudgetExceededError, BudgetWatchdog
from infra.gcs import upload_file
from instinct.train_instinct import append_jsonl


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute zero-mean, unit-std GRPO advantages within a group."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n
    return [(r - mean) / std for r in rewards]


def _completion_token_logprobs(model, processor, messages: list[dict], images: list, reply_text: str):
    import torch
    import torch.nn.functional as F

    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_msgs = [*messages, {"role": "assistant", "content": [{"type": "text", "text": reply_text}]}]
    full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_ids = processor(text=[prompt_text], images=images, return_tensors="pt")["input_ids"]
    full_inputs = processor(text=[full_text], images=images, return_tensors="pt").to(model.device)
    prompt_len = int(prompt_ids.shape[1])
    total_len = int(full_inputs["input_ids"].shape[1])
    if total_len <= prompt_len:
        return torch.zeros(1, device=model.device, dtype=torch.float32)

    out = model(**full_inputs)
    logits = out.logits[:, prompt_len - 1 : total_len - 1, :].float()
    targets = full_inputs["input_ids"][:, prompt_len:total_len]
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).squeeze(0)


def _rollout_token_logprobs(model, processor, rollout: dict):
    import torch

    t1_msgs = build_turn1_messages(top5=rollout["top5"], allow_zoom=True)
    lp1 = _completion_token_logprobs(model, processor, t1_msgs, [rollout["final_images"][0]], rollout["turn1"])
    if rollout["turn2"] is None:
        return lp1
    lp2 = _completion_token_logprobs(
        model, processor, rollout["final_messages"], rollout["final_images"], rollout["turn2"]
    )
    return torch.cat([lp1, lp2], dim=0)


def _sync_dir_to_gcs(local_dir: Path, gcs_dir: str | None) -> None:
    if not gcs_dir or not local_dir.exists():
        return
    for path in sorted(local_dir.iterdir()):
        if path.is_file():
            upload_file(path, gcs_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 2 Qwen3-VL Detective with 2-turn Zoom-GRPO.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/detective_grpo"))
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--model-id", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=15.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    return parser.parse_args(argv)


def train_grpo(args: argparse.Namespace) -> dict:
    """Run 2-turn Zoom-GRPO with frozen vision encoder, PEFT LoRA, and budget abort."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    watchdog = BudgetWatchdog(
        hourly_usd=args.hourly_usd,
        prior_spend_cad=args.prior_spend_cad,
        hard_cap_cad=args.hard_cap_cad,
        run_cap_cad=args.run_cap_cad,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "grpo_log.jsonl"
    summary_path = args.out_dir / "grpo_summary.json"
    adapter_dir = args.out_dir / "adapter"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_id)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    load_kwargs = {
        "dtype": dtype,
        "attn_implementation": "sdpa" if device == "cuda" else "eager",
        "use_kernels": False,
    }
    try:
        base_model = AutoModelForImageTextToText.from_pretrained(args.model_id, **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        base_model = AutoModelForImageTextToText.from_pretrained(args.model_id, **load_kwargs).to(device)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    if args.resume_adapter is not None:
        model = PeftModel.from_pretrained(base_model, str(args.resume_adapter), is_trainable=True)
    else:
        model = get_peft_model(base_model, lora_cfg)
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    cand_map = load_candidates_map(args.candidates)
    tar_paths = sorted(args.shards_dir.glob("*.tar"))
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found in {args.shards_dir}")

    t0 = time.perf_counter()
    step = 0
    aborted = False
    rewards_hist: list[float] = []

    def _on_abort() -> None:
        model.save_pretrained(adapter_dir)
        _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
        upload_file(log_path, args.gcs_out)

    try:
        while step < args.steps:
            for img, meta in iter_tar_samples(tar_paths, shuffle_shards=True, shuffle_buffer=256, seed=args.seed + step):
                cand = cand_map.get(str(meta["id"]))
                if cand is None:
                    continue

                model.eval()
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                if hasattr(model, "config"):
                    model.config.use_cache = True
                gen_batch_fn = make_batch_generate_fn(
                    model,
                    processor,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                )
                rollouts = run_two_turn_rollout_batch(
                    [img] * args.group_size,
                    [cand["top5"]] * args.group_size,
                    gen_batch_fn,
                    allow_zoom=True,
                )
                rewards = []
                for ro in rollouts:
                    ro["top5"] = cand["top5"]
                    bd = score_completion(
                        ro["final_text"],
                        float(meta["latitude"]),
                        float(meta["longitude"]),
                        str(meta["country_iso2"]),
                        zoom_box=ro["zoom_box_obj"],
                        used_zoom=ro["used_zoom"],
                    )
                    rewards.append(bd.total)

                advs = compute_group_advantages(rewards)
                mean_r = sum(rewards) / len(rewards)
                reward_std = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
                rewards_hist.append(mean_r)
                total_loss_val = 0.0
                total_kl_val = 0.0
                grad_norm = 0.0
                if any(abs(a) > 0.0 for a in advs):
                    model.train()
                    if hasattr(model, "gradient_checkpointing_enable"):
                        model.gradient_checkpointing_enable()
                    if hasattr(model, "config"):
                        model.config.use_cache = False
                    optimizer.zero_grad(set_to_none=True)
                    for ro, adv in zip(rollouts, advs):
                        with torch.no_grad():
                            with model.disable_adapter():
                                ref_lp = _rollout_token_logprobs(model, processor, ro)
                        cur_lp = _rollout_token_logprobs(model, processor, ro)
                        old_lp = cur_lp.detach()
                        ratio = torch.exp(cur_lp - old_lp)
                        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                        adv_t = torch.tensor(adv, device=cur_lp.device, dtype=torch.float32)
                        pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()
                        kl_t = (torch.exp(ref_lp.detach() - cur_lp) - (ref_lp.detach() - cur_lp) - 1.0).mean()
                        loss = (pg_loss + args.kl_coef * kl_t) / float(args.group_size)
                        loss.backward()
                        total_loss_val += float(loss.detach())
                        total_kl_val += float(kl_t.detach()) / float(args.group_size)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    optimizer.step()

                step += 1
                zoom_frac = sum(r["used_zoom"] for r in rollouts) / len(rollouts)
                append_jsonl(
                    log_path,
                    {
                        "step": step,
                        "mean_reward": round(mean_r, 4),
                        "reward_std": round(reward_std, 4),
                        "zoom_frac": round(zoom_frac, 3),
                        "loss": round(total_loss_val, 5),
                        "kl": round(total_kl_val, 5),
                        "grad_norm": round(grad_norm, 4),
                    },
                )
                if step == 1 or step % 5 == 0:
                    print(
                        f"[grpo] step={step}/{args.steps} reward={mean_r:.3f}+/-{reward_std:.3f} "
                        f"zoom={zoom_frac:.2f} kl={total_kl_val:.4f} grad={grad_norm:.3f} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
                if step % 5 == 0:
                    watchdog.check_or_abort(on_abort=_on_abort)
                if args.eval_every > 0 and step % args.eval_every == 0:
                    model.save_pretrained(adapter_dir)
                    _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
                    upload_file(log_path, args.gcs_out)
                if step >= args.steps:
                    break
    except BudgetExceededError as exc:
        aborted = True
        print(f"ABORTED GRPO: {exc}")

    model.save_pretrained(adapter_dir)
    _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
    summary = {
        "steps": step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean_reward_last20": round(sum(rewards_hist[-20:]) / max(1, len(rewards_hist[-20:])), 4),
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
    summary = train_grpo(args)
    print(f"GRPO complete: {summary}")


if __name__ == "__main__":
    main()
