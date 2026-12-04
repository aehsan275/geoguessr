import argparse
import json
from pathlib import Path
import time

import numpy as np

from data.dataset import iter_transformed_batches, make_torch_dataloader
from data.transforms import SIGLIP_IMAGE_SIZE


def _validate_batch(images, geocell_ids) -> int:
    if len(images.shape) != 4 or tuple(images.shape[1:]) != (3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE):
        raise AssertionError(f"Unexpected image batch shape: {tuple(images.shape)}")
    img_np = images if isinstance(images, np.ndarray) else images.cpu().numpy()
    if not bool(np.isfinite(img_np).all()):
        raise AssertionError("Non-finite pixel values in batch")
    g_arr = geocell_ids if isinstance(geocell_ids, np.ndarray) else geocell_ids.cpu().numpy()
    if g_arr.min() < 0 or g_arr.max() >= 5000:
        raise AssertionError(f"Geocell ID out of [0, 5000): [{g_arr.min()}, {g_arr.max()}]")
    return int(images.shape[0])


def run_smoke_test(
    shards_dir: Path,
    batch_size: int = 32,
    num_batches: int = 10,
    device: str = "auto",
    num_workers: int = 4,
) -> dict:
    """Verify shard streaming, transform shapes, label ranges, and throughput."""
    train_shards = sorted(shards_dir.glob("train_1m_*.tar"))
    test_shard = shards_dir / "test_5000.tar"
    val_shard = shards_dir / "val_200.tar"
    if not train_shards:
        if test_shard.exists():
            train_shards = [test_shard]
        elif val_shard.exists():
            train_shards = [val_shard]
        else:
            raise FileNotFoundError(f"No packed shards found in {shards_dir}")

    use_torch, target_device, gpu_name, bf16_ok = False, "cpu", "cpu", False
    try:
        import torch

        use_torch = True
        target_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if target_device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            bf16_ok = torch.cuda.is_bf16_supported()
    except ImportError:
        pass

    def _loader(paths: list[Path], train: bool, workers: int):
        if use_torch:
            return make_torch_dataloader(
                paths, batch_size=batch_size, train=train, shuffle_buffer=64 if train else 0, num_workers=workers
            )
        return iter_transformed_batches(paths, batch_size=batch_size, train=train, shuffle_buffer=64 if train else 0)

    t0 = time.perf_counter()
    total_images = 0
    batches_seen = 0
    for batch in _loader(train_shards, train=True, workers=num_workers):
        imgs, gids = batch["images"], batch["geocell_ids"]
        if target_device == "cuda":
            imgs = imgs.to("cuda", non_blocking=True)
            gids = gids.to("cuda", non_blocking=True)
        total_images += _validate_batch(imgs, gids)
        batches_seen += 1
        if batches_seen >= num_batches:
            break

    if val_shard.exists():
        val_batch = next(iter(_loader([val_shard], train=False, workers=0)))
        _validate_batch(val_batch["images"], val_batch["geocell_ids"])

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "device": target_device,
        "gpu_name": gpu_name,
        "bf16_supported": bf16_ok,
        "batches": batches_seen,
        "images": total_images,
        "elapsed_s": round(elapsed, 3),
        "imgs_per_sec": round(total_images / elapsed, 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Smoke-test packed WebDataset shards and transforms.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-batches", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_smoke_test(
        args.shards_dir,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        device=args.device,
        num_workers=args.num_workers,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Smoke test passed: {report}")


if __name__ == "__main__":
    main()
