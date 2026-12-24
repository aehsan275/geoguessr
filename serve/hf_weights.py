from pathlib import Path

from common.hf import download_hf_file

DEFAULT_HF_REPO_ID = "aehsan/geoguessr-active-zoom"
DEFAULT_HF_CHECKPOINT_FILENAME = "best.pt"
DEFAULT_HF_GEOCELLS_FILENAME = "geocells_12k.parquet"
DEFAULT_LOCAL_CHECKPOINT = Path("checkpoints/active_zoom_gsv_final/best.pt")
DEFAULT_LOCAL_GEOCELLS = Path("data/splits/geocells_12k.parquet")


def ensure_local_artifacts(
    checkpoint: Path | None = None,
    geocells: Path | None = None,
    repo_id: str = DEFAULT_HF_REPO_ID,
    auto_download: bool = True,
    candidates: tuple[Path, ...] = (DEFAULT_LOCAL_CHECKPOINT,),
) -> tuple[Path, Path]:
    """Resolve local checkpoint and geocell table paths, downloading from Hugging Face if missing."""
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        ckpt_path = checkpoint
    else:
        existing = next((p for p in candidates if p.exists()), None)
        if existing is not None:
            ckpt_path = existing
        elif auto_download:
            print(
                f"Downloading {DEFAULT_HF_CHECKPOINT_FILENAME} from https://huggingface.co/{repo_id} -> {DEFAULT_LOCAL_CHECKPOINT}",
                flush=True,
            )
            ckpt_path = download_hf_file(
                repo_id,
                DEFAULT_HF_CHECKPOINT_FILENAME,
                DEFAULT_LOCAL_CHECKPOINT,
                repo_type="model",
            )
        else:
            raise FileNotFoundError(
                f"No local checkpoint found at {DEFAULT_LOCAL_CHECKPOINT} (auto-download disabled)."
            )

    geo_target = geocells if geocells is not None else DEFAULT_LOCAL_GEOCELLS
    if geo_target.exists():
        geo_path = geo_target
    elif geocells in (None, DEFAULT_LOCAL_GEOCELLS) and auto_download:
        print(
            f"Downloading {DEFAULT_HF_GEOCELLS_FILENAME} from https://huggingface.co/{repo_id} -> {DEFAULT_LOCAL_GEOCELLS}",
            flush=True,
        )
        geo_path = download_hf_file(
            repo_id,
            DEFAULT_HF_GEOCELLS_FILENAME,
            DEFAULT_LOCAL_GEOCELLS,
            repo_type="model",
        )
    else:
        raise FileNotFoundError(f"Geocell table not found: {geo_target}")

    return ckpt_path, geo_path
