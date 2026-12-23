from pathlib import Path

import torch

from instinct.model_soup import blend_checkpoints


def test_blend_checkpoints_weight_soup(tmp_path: Path):
    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    out = tmp_path / "soup.pt"

    torch.save(
        {
            "config": {"backbone_name": "dummy"},
            "model": {
                "w": torch.tensor([1.0, 3.0], dtype=torch.float32),
                "n": torch.tensor([7], dtype=torch.int64),
            },
        },
        ckpt_a,
    )
    torch.save(
        {
            "config": {"backbone_name": "dummy"},
            "model": {
                "w": torch.tensor([3.0, 7.0], dtype=torch.float32),
                "n": torch.tensor([9], dtype=torch.int64),
            },
        },
        ckpt_b,
    )

    blend_checkpoints(ckpt_a, ckpt_b, alpha=0.5, out_path=out)
    merged = torch.load(out, map_location="cpu", weights_only=False)
    assert torch.allclose(merged["model"]["w"], torch.tensor([2.0, 5.0]))
    assert merged["model"]["n"].tolist() == [7]
    assert merged["soup_alpha"] == 0.5
