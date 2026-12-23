import argparse
from pathlib import Path


def blend_checkpoints(ckpt_a_path: Path, ckpt_b_path: Path, alpha: float, out_path: Path) -> Path:
    """Linearly interpolate weights `(1 - alpha) * A + alpha * B` of two compatible Stage 1 checkpoints."""
    import torch

    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    ckpt_a = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    state_a = ckpt_a["model"]
    state_b = ckpt_b["model"]

    if set(state_a.keys()) != set(state_b.keys()):
        raise ValueError("Checkpoint state_dict keys do not match")

    merged = {}
    w_a = 1.0 - float(alpha)
    w_b = float(alpha)
    for k, va in state_a.items():
        vb = state_b[k]
        if va.shape != vb.shape:
            raise ValueError(f"Shape mismatch for {k}: {va.shape} vs {vb.shape}")
        if va.is_floating_point():
            merged[k] = (w_a * va.float() + w_b * vb.float()).to(va.dtype)
        else:
            merged[k] = va.clone()

    out_payload = {
        "config": ckpt_a["config"],
        "model": merged,
        "soup_alpha": float(alpha),
        "soup_sources": [str(ckpt_a_path), str(ckpt_b_path)],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Blend two compatible Stage 1 Instinct checkpoints in weight space.")
    p.add_argument("--ckpt-a", type=Path, required=True)
    p.add_argument("--ckpt-b", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = blend_checkpoints(args.ckpt_a, args.ckpt_b, args.alpha, args.out)
    print(f"Saved model soup (alpha={args.alpha}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
