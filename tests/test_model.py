import numpy as np
import pytest

from instinct.model import DEFAULT_BACKBONE, InstinctConfig, compute_sparse_soft_ce_np


def test_instinct_config_roundtrip():
    cfg = InstinctConfig(num_geocells=120, num_countries=15, grad_checkpointing=False)
    d = cfg.to_dict()
    assert d["backbone_name"] == DEFAULT_BACKBONE
    restored = InstinctConfig.from_dict({**d, "unknown_extra_key": 123})
    assert restored == cfg


def test_compute_sparse_soft_ce_matches_dense():
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(4, 5))
    targets = np.array([0, 2, 4, 1], dtype=np.int64)
    neighbor_ids = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 0],
        ],
        dtype=np.int64,
    )
    neighbor_probs = np.array(
        [
            [0.8, 0.2],
            [0.7, 0.3],
            [0.9, 0.1],
            [0.6, 0.4],
            [0.75, 0.25],
        ],
        dtype=np.float32,
    )

    sparse_loss = compute_sparse_soft_ce_np(logits, targets, neighbor_ids, neighbor_probs)

    dense_targets = np.zeros((4, 5), dtype=np.float64)
    for i, t in enumerate(targets):
        for j, p in zip(neighbor_ids[t], neighbor_probs[t]):
            dense_targets[i, j] = p
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    dense_loss = float(-np.sum(dense_targets * log_probs, axis=1).mean())

    assert sparse_loss == pytest.approx(dense_loss, abs=1e-6)
