from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess


def gcloud_bin() -> str:
    """Locate the `gcloud` CLI binary on PATH."""
    gcloud = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not gcloud:
        raise FileNotFoundError("gcloud CLI not found on PATH")
    return gcloud


def list_names(gcs_dir: str) -> set[str]:
    """Return object basenames under `gcs_dir`, or empty set if missing."""
    uri = gcs_dir.rstrip("/") + "/"
    res = subprocess.run([gcloud_bin(), "storage", "ls", uri], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/").rsplit("/", 1)[-1] for line in res.stdout.splitlines() if line.strip()}


def upload_file(local_path: Path, gcs_dir: str | None) -> None:
    """Upload `local_path` into `gcs_dir` if `gcs_dir` is set and file exists."""
    if not gcs_dir or not local_path.exists():
        return
    dest = f"{gcs_dir.rstrip('/')}/{local_path.name}"
    subprocess.run([gcloud_bin(), "storage", "cp", str(local_path), dest], check=True)


def upload_files_batch(local_paths: list[Path], gcs_dir: str | None, unlink: bool = False) -> int:
    """Upload multiple existing files in one `gcloud storage cp` call and optionally unlink them."""
    if not gcs_dir:
        return 0
    existing = [p for p in local_paths if p.exists()]
    if not existing:
        return 0
    dest = f"{gcs_dir.rstrip('/')}/"
    subprocess.run([gcloud_bin(), "storage", "cp", *[str(p) for p in existing], dest], check=True)
    if unlink:
        for p in existing:
            p.unlink(missing_ok=True)
    return len(existing)


class AsyncGCSUploader:
    """Background single-worker GCS uploader so GPU training never stalls on checkpoint sync."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._futures: list[Future] = []

    def submit(self, local_path: Path, gcs_dir: str | None) -> None:
        if not gcs_dir or not local_path.exists():
            return
        self._futures.append(self._pool.submit(upload_file, local_path, gcs_dir))

    def wait_all(self) -> None:
        for fut in self._futures:
            fut.result()
        self._futures.clear()

    def close(self) -> None:
        try:
            self.wait_all()
        finally:
            self._pool.shutdown(wait=True)


def download_file(gcs_dir: str | None, filename: str, local_path: Path) -> bool:
    """Download `filename` from `gcs_dir` into `local_path`; return True on success."""
    if not gcs_dir:
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    src = f"{gcs_dir.rstrip('/')}/{filename}"
    res = subprocess.run([gcloud_bin(), "storage", "cp", src, str(local_path)], capture_output=True, text=True)
    return res.returncode == 0 and local_path.exists()
