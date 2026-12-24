import argparse
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import random
import tarfile
import threading
import uuid

from PIL import Image

from common.geo import geoguessr_score, haversine_km
from instinct.eval_active_zoom import load_active_zoom_checkpoint
from instinct.geo_targets import GeocellTable, load_geocell_table
from serve.hf_weights import DEFAULT_HF_REPO_ID, ensure_local_artifacts
from serve.predict import predict_image
from serve.validate_photo import PhotoValidationError, validate_uploaded_photo

DEFAULT_CHECKPOINT_CANDIDATES = (
    Path("checkpoints/active_zoom_gsv_final/best.pt"),
    Path("checkpoints/instinct_gsv_weakness_pro/best.pt"),
    Path("checkpoints/active_zoom_gsv_pro/best.pt"),
    Path("checkpoints/active_zoom_gsv/best.pt"),
)
DEFAULT_ROUND_TAR = Path("checkpoints/acw_val_2998.tar")
DEFAULT_GEOCELLS = Path("data/splits/geocells_12k.parquet")
DEFAULT_WEB_HTML = Path("web/index.html")


def resolve_default_checkpoint() -> Path:
    """Return the highest-priority local checkpoint that exists on disk."""
    for p in DEFAULT_CHECKPOINT_CANDIDATES:
        if p.exists():
            return p
    return DEFAULT_CHECKPOINT_CANDIDATES[0]


def index_round_tar(tar_path: Path) -> list[dict]:
    """Index `(jpg_offset, jpg_size, meta)` entries from a WebDataset `.tar` without loading images."""
    if not tar_path.exists():
        return []
    pending: dict[str, dict] = {}
    entries: list[dict] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            stem, _, ext = member.name.rpartition(".")
            ext = ext.lower()
            if not stem or ext not in ("jpg", "jpeg", "json"):
                continue
            rec = pending.setdefault(stem, {})
            if ext in ("jpg", "jpeg"):
                rec["jpg_offset"] = int(member.offset_data)
                rec["jpg_size"] = int(member.size)
            else:
                f = tf.extractfile(member)
                if f is not None:
                    rec["meta"] = json.loads(f.read().decode("utf-8"))
            if "jpg_offset" in rec and "meta" in rec:
                pending.pop(stem)
                meta = rec["meta"]
                entries.append(
                    {
                        "id": str(meta.get("id", stem)),
                        "lat": float(meta["latitude"]),
                        "lon": float(meta["longitude"]),
                        "country_iso2": str(meta.get("country_iso2", "")),
                        "region": str(meta.get("region", "")),
                        "jpg_offset": rec["jpg_offset"],
                        "jpg_size": rec["jpg_size"],
                    }
                )
    return entries


def read_tar_jpeg(tar_path: Path, offset: int, size: int) -> bytes:
    """Read raw JPEG bytes directly from `tar_path` at `(offset, size)`."""
    with tar_path.open("rb") as f:
        f.seek(offset)
        return f.read(size)


def extract_upload_bytes(content_type: str, body: bytes, header_filename: str = "") -> tuple[bytes, str]:
    """Extract `(raw_bytes, filename)` from either `multipart/form-data` or a raw image body."""
    ct = (content_type or "").strip()
    if ct.lower().startswith("multipart/form-data"):
        raw_msg = f"Content-Type: {ct}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
        msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
        for part in msg.iter_parts():
            if part.get_content_disposition() == "form-data":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    return payload, part.get_filename() or header_filename or "upload"
        return b"", header_filename or "upload"
    return body, header_filename or "upload"


class GeoGuessrWebState:
    """Thread-safe server state holding the model, geocell table, round pool, and active games."""

    def __init__(
        self,
        az_model,
        table: GeocellTable,
        round_tar: Path,
        checkpoint_label: str,
        web_html_path: Path = DEFAULT_WEB_HTML,
        device: str = "cpu",
    ) -> None:
        self.az_model = az_model
        self.table = table
        self.round_tar = round_tar
        self.checkpoint_label = checkpoint_label
        self.web_html_path = web_html_path
        self.device = device
        self.pool = index_round_tar(round_tar)
        self.games: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def predict(self, image: Image.Image) -> dict:
        with self._infer_lock:
            return predict_image(self.az_model, image, self.table, device=self.device)

    def create_game(self, num_rounds: int = 5) -> dict:
        if len(self.pool) < num_rounds:
            raise RuntimeError(f"Round pool has only {len(self.pool)} items, need {num_rounds}")
        chosen = random.sample(self.pool, num_rounds)
        game_id = uuid.uuid4().hex[:12]
        game = {
            "game_id": game_id,
            "rounds": chosen,
            "results": [None] * num_rounds,
            "human_total": 0.0,
            "ai_total": 0.0,
        }
        with self._lock:
            self.games[game_id] = game
        return {"game_id": game_id, "num_rounds": num_rounds}

    def get_round_image(self, game_id: str, round_idx: int) -> bytes:
        with self._lock:
            game = self.games.get(game_id)
            if game is None or not (0 <= round_idx < len(game["rounds"])):
                raise KeyError("Game or round not found")
            entry = game["rounds"][round_idx]
        return read_tar_jpeg(self.round_tar, entry["jpg_offset"], entry["jpg_size"])

    def submit_guess(self, game_id: str, round_idx: int, human_lat: float, human_lon: float) -> dict:
        if not (-90.0 <= human_lat <= 90.0 and -180.0 <= human_lon <= 180.0):
            raise ValueError("Coordinates out of range: lat in [-90, 90], lon in [-180, 180]")

        with self._lock:
            game = self.games.get(game_id)
            if game is None or not (0 <= round_idx < len(game["rounds"])):
                raise KeyError("Game or round not found")
            if game["results"][round_idx] is not None:
                return game["results"][round_idx]
            entry = game["rounds"][round_idx]

        jpg_bytes = read_tar_jpeg(self.round_tar, entry["jpg_offset"], entry["jpg_size"])
        with Image.open(io.BytesIO(jpg_bytes)) as im:
            ai_pred = self.predict(im.convert("RGB"))

        actual_lat = entry["lat"]
        actual_lon = entry["lon"]
        h_km = haversine_km(human_lat, human_lon, actual_lat, actual_lon)
        h_score = round(geoguessr_score(h_km), 2)
        ai_km = haversine_km(ai_pred["pred_lat"], ai_pred["pred_lon"], actual_lat, actual_lon)
        ai_score = round(geoguessr_score(ai_km), 2)

        with self._lock:
            if game["results"][round_idx] is not None:
                return game["results"][round_idx]
            game["human_total"] = round(game["human_total"] + h_score, 2)
            game["ai_total"] = round(game["ai_total"] + ai_score, 2)
            result = {
                "round_idx": round_idx,
                "actual": {
                    "lat": round(actual_lat, 5),
                    "lon": round(actual_lon, 5),
                    "country_iso2": entry["country_iso2"],
                    "region": entry["region"],
                },
                "human": {
                    "lat": round(human_lat, 5),
                    "lon": round(human_lon, 5),
                    "distance_km": round(h_km, 2),
                    "score_5000": h_score,
                },
                "ai": {
                    "lat": ai_pred["pred_lat"],
                    "lon": ai_pred["pred_lon"],
                    "country_iso2": ai_pred["pred_country_iso2"],
                    "confidence": ai_pred["top1_confidence"],
                    "distance_km": round(ai_km, 2),
                    "score_5000": ai_score,
                    "top5": ai_pred["top5"],
                    "actions": ai_pred["actions"],
                },
                "scoreboard": {
                    "human_total": game["human_total"],
                    "ai_total": game["ai_total"],
                    "rounds_completed": sum(1 for r in game["results"] if r is not None) + 1,
                    "num_rounds": len(game["rounds"]),
                },
            }
            game["results"][round_idx] = result
            return result


def create_server(state: GeoGuessrWebState, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a local-only `ThreadingHTTPServer` wired to `state`."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "GeoGuessrLocal/1.0"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, raw: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not state.web_html_path.exists():
                    self._send_json({"error": "web/index.html not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(state.web_html_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "checkpoint": state.checkpoint_label,
                        "pool_size": len(state.pool),
                        "device": state.device,
                    }
                )
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) == 6 and parts[0] == "api" and parts[1] == "game" and parts[3] == "round" and parts[5] == "image":
                try:
                    jpg = state.get_round_image(parts[2], int(parts[4]))
                except (KeyError, ValueError):
                    self._send_json({"error": "Round not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(jpg, "image/jpeg")
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/game/new":
                try:
                    game = state.create_game(num_rounds=5)
                except RuntimeError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_json(game)
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) == 6 and parts[0] == "api" and parts[1] == "game" and parts[3] == "round" and parts[5] == "guess":
                try:
                    data = json.loads(self._read_body().decode("utf-8"))
                    res = state.submit_guess(parts[2], int(parts[4]), float(data["lat"]), float(data["lon"]))
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(res)
                return

            if path == "/api/predict-photo":
                body = self._read_body()
                raw_img, fname = extract_upload_bytes(
                    self.headers.get("Content-Type", ""),
                    body,
                    self.headers.get("X-Filename", ""),
                )
                try:
                    clean_img, meta = validate_uploaded_photo(raw_img, filename=fname)
                except PhotoValidationError as exc:
                    self._send_json({"error": exc.message, "code": exc.code}, HTTPStatus.BAD_REQUEST)
                    return
                pred = state.predict(clean_img)
                self._send_json({"validation": meta, "prediction": pred})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run local-only GeoGuessr AI Play & Photo-Guess web app.")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--geocells", type=Path, default=None)
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO_ID)
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--round-tar", type=Path, default=DEFAULT_ROUND_TAR)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import torch

    args = parse_args(argv)
    ckpt, geocells = ensure_local_artifacts(
        args.checkpoint,
        args.geocells,
        repo_id=args.hf_repo,
        auto_download=not args.no_download,
        candidates=DEFAULT_CHECKPOINT_CANDIDATES,
    )
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    table = load_geocell_table(geocells)
    az_model, _ = load_active_zoom_checkpoint(ckpt, device=device)

    state = GeoGuessrWebState(
        az_model=az_model,
        table=table,
        round_tar=args.round_tar,
        checkpoint_label=str(ckpt),
        device=device,
    )
    server = create_server(state, host="127.0.0.1", port=args.port)
    print(f"GeoGuessr Local Web App running at http://127.0.0.1:{args.port} (ckpt={ckpt}, pool={len(state.pool)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
