import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image

from data.dataset import iter_tar_samples
from detective.eval_detective import DEFAULT_VLM_MODEL, load_candidates_map, make_batch_generate_fn
from detective.prompts import (
    build_rerank_turn1_messages,
    build_rerank_turn2_messages,
    build_turn1_messages,
    build_turn2_messages,
)
from detective.rewards import score_completion, score_rerank_completion
from detective.rollout import run_two_turn_rollout_batch
from detective.zoom_env import ZoomBox, crop_native_resolution, resize_turn1_view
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

    use_rerank = bool(rollout.get("rerank", False)) and rollout["top5"] is not None
    t1_msgs = (
        build_rerank_turn1_messages(top5=rollout["top5"], allow_zoom=True)
        if use_rerank
        else build_turn1_messages(top5=rollout["top5"], allow_zoom=True)
    )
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
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/detective_grpo"))
    parser.add_argument("--gcs-out", default=None)
    parser.add_argument("--model-id", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--rollout-backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--rollout-chunk", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prior-spend-cad", type=float, default=0.0)
    parser.add_argument("--run-cap-cad", type=float, default=15.0)
    parser.add_argument("--hard-cap-cad", type=float, default=HARD_CAP_CAD)
    parser.add_argument("--hourly-usd", type=float, default=2.25)
    parser.add_argument("--vllm-rollout-manifest", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--hf-update-manifest", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _load_trainable_lora(base_model_id: str, adapter_dir: Path | None, lora_r: int, lr: float):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(base_model_id)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    load_kwargs = {
        "dtype": dtype,
        "attn_implementation": "sdpa" if device == "cuda" else "eager",
        "use_kernels": False,
    }
    try:
        base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs).to(device)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
    else:
        model = get_peft_model(base_model, lora_cfg)
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    return model, processor, optimizer


def reconstruct_rollout_from_record(
    image: Image.Image,
    top5: list[dict] | None,
    rec: dict,
    rerank: bool = False,
) -> dict:
    """Reconstruct full rollout dict (messages, images, ZoomBox) from serialized rollout fields."""
    t1_img = resize_turn1_view(image)
    use_rerank = bool(rerank and top5 is not None)
    t1_msgs = (
        build_rerank_turn1_messages(top5=top5, allow_zoom=True)
        if use_rerank
        else build_turn1_messages(top5=top5, allow_zoom=True)
    )
    box_list = rec.get("zoom_box")
    box_obj = ZoomBox(*box_list) if box_list else None
    used_zoom = bool(rec.get("used_zoom", False))
    zoom_valid = bool(rec.get("zoom_valid", True))
    turn1 = str(rec["turn1"])
    turn2 = rec.get("turn2")

    if used_zoom and zoom_valid and box_obj is not None and turn2 is not None:
        crop_img = crop_native_resolution(image, box_obj)
        t2_msgs = (
            build_rerank_turn2_messages(t1_msgs, turn1, box_obj)
            if use_rerank
            else build_turn2_messages(t1_msgs, turn1, box_obj)
        )
        return {
            "turn1": turn1,
            "turn2": str(turn2),
            "used_zoom": True,
            "zoom_valid": True,
            "zoom_box": box_list,
            "zoom_box_obj": box_obj,
            "final_text": str(turn2),
            "final_messages": t2_msgs,
            "final_images": [t1_img, crop_img],
            "top5": top5,
            "rerank": use_rerank,
        }
    return {
        "turn1": turn1,
        "turn2": None,
        "used_zoom": used_zoom,
        "zoom_valid": zoom_valid,
        "zoom_box": box_list,
        "zoom_box_obj": box_obj,
        "final_text": turn1,
        "final_messages": t1_msgs,
        "final_images": [t1_img],
        "top5": top5,
        "rerank": use_rerank,
    }


def _apply_grpo_group_step(
    model,
    processor,
    optimizer,
    rollouts: list[dict],
    meta: dict,
    *,
    kl_coef: float,
    clip_eps: float,
    log_path: Path,
    step: int,
    total_steps: int,
    t0: float,
    rerank: bool = False,
) -> float:
    import torch

    if rerank and rollouts and rollouts[0].get("top5"):
        top5 = rollouts[0]["top5"]
        rewards = [
            score_rerank_completion(
                ro["final_text"],
                float(meta["latitude"]),
                float(meta["longitude"]),
                str(meta["country_iso2"]),
                top5,
                zoom_box=ro["zoom_box_obj"],
                used_zoom=ro["used_zoom"],
            ).total
            for ro in rollouts
        ]
    else:
        rewards = [
            score_completion(
                ro["final_text"],
                float(meta["latitude"]),
                float(meta["longitude"]),
                str(meta["country_iso2"]),
                zoom_box=ro["zoom_box_obj"],
                used_zoom=ro["used_zoom"],
            ).total
            for ro in rollouts
        ]
    advs = compute_group_advantages(rewards)
    mean_r = sum(rewards) / len(rewards)
    reward_std = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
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
        n_grp = float(len(rollouts))
        for ro, adv in zip(rollouts, advs):
            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp = _rollout_token_logprobs(model, processor, ro)
            cur_lp = _rollout_token_logprobs(model, processor, ro)
            old_lp = cur_lp.detach()
            ratio = torch.exp(cur_lp - old_lp)
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            adv_t = torch.tensor(adv, device=cur_lp.device, dtype=torch.float32)
            pg_loss = -torch.minimum(ratio * adv_t, clipped * adv_t).mean()
            kl_t = (torch.exp(ref_lp.detach() - cur_lp) - (ref_lp.detach() - cur_lp) - 1.0).mean()
            loss = (pg_loss + kl_coef * kl_t) / n_grp
            loss.backward()
            total_loss_val += float(loss.detach())
            total_kl_val += float(kl_t.detach()) / n_grp
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()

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
            f"[grpo] step={step}/{total_steps} reward={mean_r:.3f}+/-{reward_std:.3f} "
            f"zoom={zoom_frac:.2f} kl={total_kl_val:.4f} grad={grad_norm:.3f} "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return mean_r


def run_vllm_rollout_manifest(manifest_path: Path) -> None:
    """Subprocess worker: generate stochastic 2-turn rollouts for one chunk using vLLM."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(m["base_model"])
    adapter_dir = m.get("adapter_dir")
    llm_kwargs = {
        "model": m["policy_model"],
        "dtype": "bfloat16",
        "limit_mm_per_prompt": {"image": 2},
        "gpu_memory_utilization": 0.85,
        "max_model_len": 4096,
    }
    lora_req = None
    if adapter_dir:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64
        lora_req = LoRARequest("detective_adapter", 1, str(adapter_dir))
    llm = LLM(**llm_kwargs)
    seed_counter = [int(m["seed"])]

    def _gen_batch(messages_batch: list[list[dict]], images_batch: list[list]) -> list[str]:
        if not messages_batch:
            return []
        requests, params_list = [], []
        for msgs, imgs in zip(messages_batch, images_batch):
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            mm_img = imgs[0] if len(imgs) == 1 else imgs
            requests.append({"prompt": prompt, "multi_modal_data": {"image": mm_img}})
            seed_counter[0] += 1
            params_list.append(
                SamplingParams(
                    max_tokens=int(m["max_new_tokens"]),
                    temperature=float(m["temperature"]),
                    top_p=0.95,
                    seed=seed_counter[0],
                )
            )
        gen_kwargs = {"sampling_params": params_list, "use_tqdm": False}
        if lora_req is not None:
            gen_kwargs["lora_request"] = lora_req
        outputs = llm.generate(requests, **gen_kwargs)
        return [o.outputs[0].text.strip() for o in outputs]

    group_size = int(m["group_size"])
    flat_imgs, flat_top5s = [], []
    for item in m["items"]:
        img = Image.open(item["image_path"]).convert("RGB")
        flat_imgs.extend([img] * group_size)
        flat_top5s.extend([item["top5"]] * group_size)

    flat_rollouts = run_two_turn_rollout_batch(
        flat_imgs,
        flat_top5s,
        _gen_batch,
        allow_zoom=True,
        rerank=bool(m.get("rerank", False)),
    )
    grouped = []
    for idx in range(len(m["items"])):
        chunk_ro = flat_rollouts[idx * group_size : (idx + 1) * group_size]
        grouped.append(
            [
                {
                    "turn1": r["turn1"],
                    "turn2": r["turn2"],
                    "used_zoom": r["used_zoom"],
                    "zoom_valid": r["zoom_valid"],
                    "zoom_box": r["zoom_box"],
                }
                for r in chunk_ro
            ]
        )
    Path(m["out_path"]).write_text(json.dumps(grouped), encoding="utf-8")


def run_hf_update_manifest(manifest_path: Path) -> None:
    """Subprocess worker: run GRPO LoRA updates on one rollout chunk and merge policy."""
    import torch

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    adapter_dir = Path(m["adapter_dir"])
    merged_dir = Path(m["merged_dir"])
    opt_path = Path(m["optimizer_path"])
    log_path = Path(m["log_path"])

    model, processor, optimizer = _load_trainable_lora(
        m["base_model"],
        adapter_dir if (adapter_dir / "adapter_config.json").exists() else None,
        int(m["lora_r"]),
        float(m["lr"]),
    )
    if opt_path.exists():
        optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=False))

    grouped_rollouts = json.loads(Path(m["rollouts_path"]).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    step = int(m["start_step"])
    rerank = bool(m.get("rerank", False))
    rewards: list[float] = []
    for item, ro_recs in zip(m["items"], grouped_rollouts):
        img = Image.open(item["image_path"]).convert("RGB")
        rollouts = [reconstruct_rollout_from_record(img, item["top5"], rec, rerank=rerank) for rec in ro_recs]
        step += 1
        rewards.append(
            _apply_grpo_group_step(
                model,
                processor,
                optimizer,
                rollouts,
                item,
                kl_coef=float(m["kl_coef"]),
                clip_eps=float(m["clip_eps"]),
                log_path=log_path,
                step=step,
                total_steps=int(m["total_steps"]),
                t0=t0,
                rerank=rerank,
            )
        )

    model.save_pretrained(adapter_dir)
    torch.save(optimizer.state_dict(), opt_path)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    Path(m["rewards_out_path"]).write_text(json.dumps(rewards), encoding="utf-8")


def _train_grpo_vllm_chunks(args: argparse.Namespace, watchdog: BudgetWatchdog) -> tuple[int, list[float], bool]:
    log_path = args.out_dir / "grpo_log.jsonl"
    adapter_dir = args.out_dir / "adapter"
    merged_dir = args.out_dir / "merged_policy"
    opt_path = args.out_dir / "optimizer.pt"
    img_dir = args.out_dir / "chunk_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_adapter is not None and args.resume_adapter != adapter_dir and args.resume_adapter.exists():
        adapter_dir.mkdir(parents=True, exist_ok=True)
        for p in args.resume_adapter.iterdir():
            if p.is_file():
                (adapter_dir / p.name).write_bytes(p.read_bytes())

    cand_map = load_candidates_map(args.candidates)
    tar_paths = sorted(args.shards_dir.glob("*.tar"))
    if not tar_paths:
        raise FileNotFoundError(f"No .tar shards found in {args.shards_dir}")

    step = 0
    aborted = False
    rewards_hist: list[float] = []
    chunk_idx = 0

    def _collect_chunk(sample_iter, target_n: int) -> list[dict]:
        items: list[dict] = []
        for img, meta in sample_iter:
            cand = cand_map.get(str(meta["id"]))
            if cand is None:
                continue
            img_path = img_dir / f"{meta['id']}.jpg"
            img.save(img_path, format="JPEG", quality=95)
            items.append(
                {
                    "id": str(meta["id"]),
                    "image_path": str(img_path),
                    "latitude": float(meta["latitude"]),
                    "longitude": float(meta["longitude"]),
                    "country_iso2": str(meta["country_iso2"]),
                    "top5": cand["top5"],
                }
            )
            if len(items) >= target_n:
                break
        return items

    try:
        while step < args.steps:
            sample_iter = iter_tar_samples(tar_paths, shuffle_shards=True, shuffle_buffer=256, seed=args.seed + chunk_idx)
            while step < args.steps:
                chunk_n = min(max(1, args.rollout_chunk), args.steps - step)
                items = _collect_chunk(sample_iter, chunk_n)
                if not items:
                    break
                has_merged = (merged_dir / "config.json").exists()
                policy_model = str(merged_dir) if has_merged else args.model_id
                init_adapter = str(adapter_dir) if (not has_merged and (adapter_dir / "adapter_config.json").exists()) else None
                rollout_manifest = args.out_dir / f"vllm_manifest_{chunk_idx}.json"
                rollouts_path = args.out_dir / f"vllm_rollouts_{chunk_idx}.json"
                rollout_manifest.write_text(
                    json.dumps(
                        {
                            "policy_model": policy_model,
                            "base_model": args.model_id,
                            "adapter_dir": init_adapter,
                            "group_size": args.group_size,
                            "temperature": args.temperature,
                            "max_new_tokens": args.max_new_tokens,
                            "rerank": args.rerank,
                            "seed": args.seed + chunk_idx * 1000,
                            "out_path": str(rollouts_path),
                            "items": [{"id": x["id"], "image_path": x["image_path"], "top5": x["top5"]} for x in items],
                        }
                    ),
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, "-m", "detective.train_grpo", "--vllm-rollout-manifest", str(rollout_manifest)],
                    check=True,
                )
                watchdog.check_or_abort()

                update_manifest = args.out_dir / f"hf_manifest_{chunk_idx}.json"
                rewards_out = args.out_dir / f"hf_rewards_{chunk_idx}.json"
                update_manifest.write_text(
                    json.dumps(
                        {
                            "base_model": args.model_id,
                            "adapter_dir": str(adapter_dir),
                            "merged_dir": str(merged_dir),
                            "optimizer_path": str(opt_path),
                            "log_path": str(log_path),
                            "rollouts_path": str(rollouts_path),
                            "rewards_out_path": str(rewards_out),
                            "items": items,
                            "start_step": step,
                            "total_steps": args.steps,
                            "lr": args.lr,
                            "kl_coef": args.kl_coef,
                            "clip_eps": args.clip_eps,
                            "lora_r": args.lora_r,
                            "rerank": args.rerank,
                            "seed": args.seed,
                        }
                    ),
                    encoding="utf-8",
                )
                subprocess.run(
                    [sys.executable, "-m", "detective.train_grpo", "--hf-update-manifest", str(update_manifest)],
                    check=True,
                )
                rewards_hist.extend(json.loads(rewards_out.read_text(encoding="utf-8")))
                step += len(items)
                chunk_idx += 1
                _sync_dir_to_gcs(adapter_dir, f"{args.gcs_out.rstrip('/')}/adapter" if args.gcs_out else None)
                upload_file(log_path, args.gcs_out)
                watchdog.check_or_abort()
    except BudgetExceededError as exc:
        aborted = True
        print(f"ABORTED GRPO: {exc}")
    return step, rewards_hist, aborted


def train_grpo(args: argparse.Namespace) -> dict:
    """Run 2-turn Zoom-GRPO with frozen vision encoder, PEFT LoRA, and budget abort."""
    import torch

    if args.candidates is None:
        raise ValueError("--candidates is required for train-grpo")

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
    t0 = time.perf_counter()

    if args.rollout_backend == "vllm":
        step, rewards_hist, aborted = _train_grpo_vllm_chunks(args, watchdog)
    else:
        torch.manual_seed(args.seed)
        model, processor, optimizer = _load_trainable_lora(args.model_id, args.resume_adapter, args.lora_r, args.lr)
        cand_map = load_candidates_map(args.candidates)
        tar_paths = sorted(args.shards_dir.glob("*.tar"))
        if not tar_paths:
            raise FileNotFoundError(f"No .tar shards found in {args.shards_dir}")

        step = 0
        aborted = False
        rewards_hist = []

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
                        rerank=args.rerank,
                    )
                    for ro in rollouts:
                        ro["top5"] = cand["top5"]
                        ro["rerank"] = args.rerank
                    step += 1
                    rewards_hist.append(
                        _apply_grpo_group_step(
                            model,
                            processor,
                            optimizer,
                            rollouts,
                            meta,
                            kl_coef=args.kl_coef,
                            clip_eps=args.clip_eps,
                            log_path=log_path,
                            step=step,
                            total_steps=args.steps,
                            t0=t0,
                            rerank=args.rerank,
                        )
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
    if args.vllm_rollout_manifest is not None:
        run_vllm_rollout_manifest(args.vllm_rollout_manifest)
        return
    if args.hf_update_manifest is not None:
        run_hf_update_manifest(args.hf_update_manifest)
        return
    summary = train_grpo(args)
    print(f"GRPO complete: {summary}")


if __name__ == "__main__":
    main()
