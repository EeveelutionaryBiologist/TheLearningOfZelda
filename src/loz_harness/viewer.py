"""Minimalistic local HTTP replay viewer for ``loz_harness`` transcripts.

Deterministically replays any recorded v1 transcript through ``triforce._native.Game``,
streams lossless palette-indexed XOR-zlib 60 FPS NES frames to the browser, and renders
the frame-exact Cortex thought/decision stream & Hippocampus memory-write timeline
alongside the NES canvas.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import urllib.parse
import webbrowser
import zlib
from typing import Any, Sequence

import numpy as np

from .constants import FRAME_HEIGHT, FRAME_WIDTH
from .replay import (
    DEFAULT_AUDIO_RATE,
    NES_FPS,
    ReplayFrameMeta,
    load_transcript,
    replay_transcript,
    synthesize_audio_wav,
)

ASSETS_DIR = Path(__file__).resolve().parent / "viewer_assets"


@dataclass
class CompiledPlayback:
    playback_id: str
    width: int
    height: int
    num_frames: int
    palette: list[int]          # flat [r0, g0, b0, r1, g1, b1, ...]
    frames_meta: list[list[int]]
    verdict: dict[str, Any]
    frames_zlib: bytes          # zlib-compressed XOR-delta uint8 palette indices
    audio_wav: bytes | None = None
    audio_rate: int = DEFAULT_AUDIO_RATE


def compile_playback(
    transcript: dict[str, Any],
    *,
    include_non_play: bool = True,
    include_audio: bool = True,
    audio_rate: int = DEFAULT_AUDIO_RATE,
) -> CompiledPlayback:
    """Replay ``transcript`` with ``render=True``, pack lossless frames, and synthesize NES APU WAV."""
    raw_frames: list[np.ndarray] = []
    metas: list[list[int]] = []
    step_buttons: list[int] = []

    def _on_frame(rgb: np.ndarray | None, meta: ReplayFrameMeta) -> None:
        if rgb is not None:
            raw_frames.append(rgb.copy())
            metas.append(meta.to_list())
        if meta.kind != "init":
            step_buttons.append(int(meta.buttons))

    verdict = replay_transcript(
        transcript,
        render=True,
        on_frame=_on_frame,
        include_non_play=include_non_play,
    )
    start_state = verdict.pop("_start_state", None)
    end_state = verdict.pop("_end_state", None)
    if not raw_frames:
        raise RuntimeError("Replay produced zero rendered frames")

    stack = np.stack(raw_frames, axis=0)  # (N, 240, 256, 3) uint8
    n_frames = int(stack.shape[0])

    # Pack RGB triples as uint32 keys to find the exact NES palette (always <= 64 colors)
    packed = (
        stack[..., 0].astype(np.uint32)
        | (stack[..., 1].astype(np.uint32) << 8)
        | (stack[..., 2].astype(np.uint32) << 16)
    )
    uniq, inv = np.unique(packed, return_inverse=True)
    if uniq.size > 256:
        raise RuntimeError(f"Expected <= 256 unique NES colors, got {uniq.size}")

    palette: list[int] = []
    for c in uniq.tolist():
        palette.append(c & 0xFF)
        palette.append((c >> 8) & 0xFF)
        palette.append((c >> 16) & 0xFF)

    indexed = inv.astype(np.uint8).reshape(n_frames, FRAME_HEIGHT, FRAME_WIDTH)
    # Temporal XOR delta makes static NES backgrounds compress to ~1-2% of raw size
    delta = np.empty_like(indexed)
    delta[0] = indexed[0]
    if n_frames > 1:
        delta[1:] = np.bitwise_xor(indexed[1:], indexed[:-1])

    frames_zlib = zlib.compress(delta.tobytes(), level=1)
    audio_wav: bytes | None = None
    if include_audio and start_state is not None and end_state is not None:
        audio_wav = synthesize_audio_wav(
            start_state,
            end_state,
            step_buttons,
            sample_rate=audio_rate,
            prepend_init_frame_silence=True,
        )

    pid = hashlib.sha1(frames_zlib[:4096] + str(n_frames).encode("ascii")).hexdigest()[:16]
    return CompiledPlayback(
        playback_id=pid,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        num_frames=n_frames,
        palette=palette,
        frames_meta=metas,
        verdict=verdict,
        frames_zlib=frames_zlib,
        audio_wav=audio_wav,
        audio_rate=audio_rate,
    )


class ViewerLibrary:
    """Scans transcript files/folders and caches compiled playbacks thread-safely."""

    def __init__(self, paths: Sequence[str | os.PathLike[str]] = ()) -> None:
        self.paths = [Path(p).resolve() for p in paths]
        self._lock = threading.Lock()
        self._catalog: list[dict[str, Any]] = []
        self._by_id: dict[str, Path] = {}
        self._playbacks_by_key: dict[str, CompiledPlayback] = {}
        self._playbacks_by_id: dict[str, CompiledPlayback] = {}

    def scan(self) -> list[dict[str, Any]]:
        found: list[Path] = []
        for p in self.paths:
            if p.is_file() and p.suffix == ".json":
                found.append(p)
            elif p.is_dir():
                found.extend(sorted(p.rglob("*.json")))

        entries: list[dict[str, Any]] = []
        by_id: dict[str, Path] = {}
        for fp in found:
            try:
                data = load_transcript(fp)
            except Exception:
                continue
            tid = hashlib.sha1(str(fp).encode("utf-8")).hexdigest()[:10]
            sc = data.get("scenario") or {}
            res = data.get("result") or {}
            tel = data.get("telemetry") or {}
            events = tel.get("events") if isinstance(tel, dict) else None
            entries.append({
                "id": tid,
                "name": fp.name,
                "path": str(fp),
                "scenario": str(sc.get("name", "?")),
                "policy": str(data.get("policy", "?")),
                "reason": str(res.get("reason", "?")),
                "decisions": int(res.get("decisions", len(data.get("actions") or []))),
                "hasTelemetry": bool(events),
            })
            by_id[tid] = fp

        with self._lock:
            self._catalog = entries
            self._by_id = by_id
        return entries

    def get_transcript(self, tid: str) -> dict[str, Any] | None:
        with self._lock:
            fp = self._by_id.get(tid)
        if fp is None or not fp.is_file():
            self.scan()
            with self._lock:
                fp = self._by_id.get(tid)
        if fp is None or not fp.is_file():
            return None
        return load_transcript(fp)

    def get_or_compile(self, tid: str) -> tuple[dict[str, Any], CompiledPlayback] | None:
        with self._lock:
            fp = self._by_id.get(tid)
        if fp is None:
            self.scan()
            with self._lock:
                fp = self._by_id.get(tid)
        if fp is None or not fp.is_file():
            return None

        mtime_ns = fp.stat().st_mtime_ns
        cache_key = f"{fp}:{mtime_ns}"
        transcript = load_transcript(fp)
        with self._lock:
            cached = self._playbacks_by_key.get(cache_key)
        if cached is not None:
            return transcript, cached

        pb = compile_playback(transcript)
        with self._lock:
            self._playbacks_by_key[cache_key] = pb
            self._playbacks_by_id[pb.playback_id] = pb
        return transcript, pb

    def compile_ad_hoc(self, transcript: dict[str, Any]) -> CompiledPlayback:
        key = hashlib.sha1(json.dumps(transcript, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        with self._lock:
            cached = self._playbacks_by_key.get(key)
        if cached is not None:
            return cached
        pb = compile_playback(transcript)
        with self._lock:
            self._playbacks_by_key[key] = pb
            self._playbacks_by_id[pb.playback_id] = pb
        return pb

    def get_frames_zlib(self, playback_id: str) -> bytes | None:
        with self._lock:
            pb = self._playbacks_by_id.get(playback_id)
        return pb.frames_zlib if pb is not None else None

    def get_audio_wav(self, playback_id: str) -> bytes | None:
        with self._lock:
            pb = self._playbacks_by_id.get(playback_id)
        return pb.audio_wav if pb is not None else None


def make_handler(library: ViewerLibrary) -> type[BaseHTTPRequestHandler]:
    class ReplayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal clean unless errors occur

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Any) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    (ASSETS_DIR / "index.html").read_bytes(),
                )
                return
            if path == "/viewer.css":
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/css; charset=utf-8",
                    (ASSETS_DIR / "viewer.css").read_bytes(),
                )
                return
            if path == "/viewer.js":
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/javascript; charset=utf-8",
                    (ASSETS_DIR / "viewer.js").read_bytes(),
                )
                return
            if path == "/api/info":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "harness": "loz_harness",
                        "version": "0.1.0",
                        "transcripts": library.scan(),
                    },
                )
                return

            if path.startswith("/api/transcripts/"):
                rest = path[len("/api/transcripts/") :]
                parts = [p for p in rest.split("/") if p]
                if len(parts) == 1:
                    t = library.get_transcript(parts[0])
                    if t is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "transcript not found"})
                        return
                    self._send_json(HTTPStatus.OK, t)
                    return
                if len(parts) == 2 and parts[1] == "playback":
                    try:
                        res = library.get_or_compile(parts[0])
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                        return
                    if res is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "transcript not found"})
                        return
                    transcript, pb = res
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "playback_id": pb.playback_id,
                            "width": pb.width,
                            "height": pb.height,
                            "num_frames": pb.num_frames,
                            "nes_fps": NES_FPS,
                            "has_audio": pb.audio_wav is not None,
                            "palette": pb.palette,
                            "frames_meta": pb.frames_meta,
                            "verdict": pb.verdict,
                            "transcript": transcript,
                        },
                    )
                    return

            if path.startswith("/api/playback/") and path.endswith("/frames.zlib"):
                pid = path[len("/api/playback/") : -len("/frames.zlib")]
                blob = library.get_frames_zlib(pid)
                if blob is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "playback not found"})
                    return
                self._send_bytes(HTTPStatus.OK, "application/octet-stream", blob)
                return

            if path.startswith("/api/playback/") and path.endswith("/audio.wav"):
                pid = path[len("/api/playback/") : -len("/audio.wav")]
                wav = library.get_audio_wav(pid)
                if wav is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "audio not available"})
                    return
                self._send_bytes(HTTPStatus.OK, "audio/wav", wav)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/playback":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                transcript = json.loads(raw.decode("utf-8"))
                pb = library.compile_ad_hoc(transcript)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "playback_id": pb.playback_id,
                    "width": pb.width,
                    "height": pb.height,
                    "num_frames": pb.num_frames,
                    "nes_fps": NES_FPS,
                    "has_audio": pb.audio_wav is not None,
                    "palette": pb.palette,
                    "frames_meta": pb.frames_meta,
                    "verdict": pb.verdict,
                    "transcript": transcript,
                },
            )

    return ReplayHandler


def start_viewer_server(
    paths: Sequence[str | os.PathLike[str]] = (),
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, int]:
    """Bind and return ``(server, bound_port)`` (auto-incrementing port if occupied)."""
    library = ViewerLibrary(paths)
    library.scan()
    handler = make_handler(library)
    last_err: OSError | None = None
    for candidate in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer((host, candidate), handler)
            return srv, candidate
        except OSError as exc:
            last_err = exc
    raise OSError(f"Could not bind viewer server on ports {port}..{port + 19}: {last_err}")


def serve_viewer(
    paths: Sequence[str | os.PathLike[str]] = (),
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> int:
    srv, bound_port = start_viewer_server(paths, host=host, port=port)
    url = f"http://{host}:{bound_port}/"
    print(f"loz-harness viewer listening at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
