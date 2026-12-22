from collections.abc import Iterator
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from data.transforms import SIGLIP_IMAGE_SIZE, transform_image


def _iter_raw_tar_pairs(tar_path: Path) -> Iterator[tuple[Image.Image, dict]]:
    pending: dict[str, dict[str, bytes]] = {}
    with tarfile.open(tar_path, "r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            payload = f.read()
            stem, _, ext = member.name.rpartition(".")
            ext = ext.lower()
            if not stem or ext not in ("jpg", "jpeg", "json"):
                continue
            key = "jpg" if ext in ("jpg", "jpeg") else "json"
            pair = pending.setdefault(stem, {})
            pair[key] = payload
            if "jpg" in pair and "json" in pair:
                pending.pop(stem)
                with Image.open(io.BytesIO(pair["jpg"])) as img:
                    rgb = img.convert("RGB")
                meta = json.loads(pair["json"].decode("utf-8"))
                yield rgb, meta


def iter_tar_samples(
    tar_paths: list[Path],
    shuffle_shards: bool = False,
    shuffle_buffer: int = 0,
    seed: int = 42,
) -> Iterator[tuple[Image.Image, dict]]:
    """Stream `(RGB PIL image, metadata)` pairs from WebDataset `.tar` shards."""
    rng = np.random.default_rng(seed)
    paths = list(tar_paths)
    if shuffle_shards and len(paths) > 1:
        perm = rng.permutation(len(paths))
        paths = [paths[int(i)] for i in perm]

    def _stream() -> Iterator[tuple[Image.Image, dict]]:
        for p in paths:
            yield from _iter_raw_tar_pairs(p)

    if shuffle_buffer <= 1:
        yield from _stream()
        return

    buf: list[tuple[Image.Image, dict]] = []
    for sample in _stream():
        buf.append(sample)
        if len(buf) >= shuffle_buffer:
            idx = int(rng.integers(0, len(buf)))
            buf[idx], buf[-1] = buf[-1], buf[idx]
            yield buf.pop()
    while buf:
        idx = int(rng.integers(0, len(buf)))
        buf[idx], buf[-1] = buf[-1], buf[idx]
        yield buf.pop()


def _collate_batch(items: list[tuple[np.ndarray, dict]]) -> dict:
    images = np.stack([x[0] for x in items], axis=0)
    metas = [x[1] for x in items]
    return {
        "images": images,
        "geocell_ids": np.array([m["geocell_id"] for m in metas], dtype=np.int64),
        "dlat": np.array([m["dlat"] for m in metas], dtype=np.float32),
        "dlon": np.array([m["dlon"] for m in metas], dtype=np.float32),
        "lats": np.array([m["latitude"] for m in metas], dtype=np.float64),
        "lons": np.array([m["longitude"] for m in metas], dtype=np.float64),
        "countries": [m["country_iso2"] for m in metas],
        "ids": [m["id"] for m in metas],
    }


def iter_transformed_batches(
    tar_paths: list[Path],
    batch_size: int,
    train: bool = False,
    size: int = SIGLIP_IMAGE_SIZE,
    shuffle_buffer: int = 0,
    seed: int = 42,
) -> Iterator[dict]:
    """Yield NumPy batches `(B, 3, H, W)` + targets from `.tar` shards."""
    rng = np.random.default_rng(seed)
    batch: list[tuple[np.ndarray, dict]] = []
    for img, meta in iter_tar_samples(tar_paths, shuffle_shards=train, shuffle_buffer=shuffle_buffer, seed=seed):
        arr = transform_image(img, train=train, size=size, rng=rng)
        batch.append((arr, meta))
        if len(batch) == batch_size:
            yield _collate_batch(batch)
            batch = []
    if batch:
        yield _collate_batch(batch)


def partition_shards_for_worker(
    tar_paths: list[Path],
    worker_id: int,
    num_workers: int,
    shuffle: bool = False,
    seed: int = 42,
) -> list[Path]:
    """Deterministically shuffle shards (when `shuffle=True`) before slicing per worker."""
    paths = list(tar_paths)
    if shuffle and len(paths) > 1:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(paths))
        paths = [paths[int(i)] for i in perm]
    if num_workers <= 1:
        return paths
    return paths[worker_id::num_workers]


def make_torch_dataloader(
    tar_paths: list[Path],
    batch_size: int,
    train: bool = False,
    size: int = SIGLIP_IMAGE_SIZE,
    shuffle_buffer: int = 0,
    num_workers: int = 4,
    seed: int = 42,
    prefetch_factor: int = 2,
    drop_last: bool = False,
):
    """Build a multi-worker PyTorch DataLoader over packed `.tar` shards."""
    import torch
    from torch.utils.data import DataLoader, IterableDataset, get_worker_info

    class _ShardDataset(IterableDataset):
        def __init__(self) -> None:
            self.epoch = 0

        def __iter__(self):
            info = get_worker_info()
            epoch_seed = seed + self.epoch
            if info is None:
                worker_paths = partition_shards_for_worker(tar_paths, 0, 1, shuffle=train, seed=epoch_seed)
                worker_seed = epoch_seed
            else:
                worker_paths = partition_shards_for_worker(
                    tar_paths, info.id, info.num_workers, shuffle=train, seed=epoch_seed
                )
                worker_seed = epoch_seed + info.id
            rng = np.random.default_rng(worker_seed)
            for img, meta in iter_tar_samples(
                worker_paths, shuffle_shards=train, shuffle_buffer=shuffle_buffer, seed=worker_seed
            ):
                yield transform_image(img, train=train, size=size, rng=rng), meta

    def _torch_collate(items):
        batch = _collate_batch(items)
        return {
            "images": torch.from_numpy(batch["images"]),
            "geocell_ids": torch.from_numpy(batch["geocell_ids"]),
            "dlat": torch.from_numpy(batch["dlat"]),
            "dlon": torch.from_numpy(batch["dlon"]),
            "lats": batch["lats"],
            "lons": batch["lons"],
            "countries": batch["countries"],
            "ids": batch["ids"],
        }

    eff_workers = min(num_workers, len(tar_paths)) if tar_paths else 0
    kwargs = {}
    if eff_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = True
    return DataLoader(
        _ShardDataset(),
        batch_size=batch_size,
        num_workers=eff_workers,
        collate_fn=_torch_collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        **kwargs,
    )
