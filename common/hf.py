import os
from pathlib import Path
import shutil
import subprocess

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download, hf_hub_url


def download_hf_file(repo_id: str, filename: str, dest: Path, repo_type: str = "dataset") -> Path:
    """Download a Hugging Face file via `curl -4` (resumable) with Hub fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.part")
    if dest.exists() and dest.stat().st_size > 0 and not part.exists():
        return dest

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type=repo_type)
        subprocess.run([curl_bin, "-4", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(part), url], check=True)
        part.replace(dest)
        return dest

    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type))
    if cached != dest:
        shutil.copy2(cached, part)
        part.replace(dest)
    return dest
