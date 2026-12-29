"""Recorded episode transcripts, Cortex/Hippocampus telemetry schema, and deterministic replay.

Transcript format v1 (JSON):
- Compact & deterministic: stores ``scenario``, ``seed``, ``frame_skip``, ``actions``
  (list of ``[move_face, use_weapon]``), ``result``, ``signature``, and optional
  ``telemetry`` (Cortex decisions/thoughts + Hippocampus memory writes, matching
  TrainingOfTheAgent's viewer schema).
- Deterministic verification replays ``actions`` through a fresh ``ZeldaSession`` and
  checks the final RAM/state signature matches the recorded run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Callable, Mapping
import wave

import numpy as np

from ._native_loader import load_native

from .constants import (
    ADDR_INV_BOMBS,
    ADDR_INV_KEYS,
    ADDR_INV_RUPEES,
    ADDR_INV_SWORD,
    ADDR_INV_TRIFORCE,
    ADDR_LEVEL,
    ADDR_MODE,
    ADDR_OBJ_X,
    ADDR_OBJ_Y,
    ADDR_ROOM_ID,
    FRAME_SKIP,
    MODE_CAVE,
    MODE_CELLAR,
    MODE_SHORTCUT_CAVE,
    REASONS,
)
from .intent import Intent, IntentMode
from .obs import EVENT_NAMES, decode_hearts_half
from .scenario import Scenario
from .stepper import StepOutcome, ZeldaSession
from .vec_env import _evaluate_end

TRANSCRIPT_FORMAT = 1


def state_signature(ram: np.ndarray, play_frames: int, decisions: int) -> str:
    """Compact deterministic SHA-1 digest of the live NES state at episode end."""
    h = hashlib.sha1()
    h.update(ram.tobytes())
    h.update(int(play_frames).to_bytes(8, "little"))
    h.update(int(decisions).to_bytes(8, "little"))
    return h.hexdigest()[:16]


def scenario_from_dict(d: Mapping[str, Any]) -> Scenario:
    """Reconstruct a ``Scenario`` from ``Scenario.to_dict()``."""
    raw_intent = d.get("initial_intent") or {}
    mode_name = str(raw_intent.get("mode", "COMBAT"))
    mode = IntentMode[mode_name] if mode_name in IntentMode.__members__ else IntentMode.COMBAT
    span_raw = raw_intent.get("span")
    span = (int(span_raw[0]), int(span_raw[1])) if isinstance(span_raw, (list, tuple)) and len(span_raw) == 2 else None
    intent = Intent(
        mode=mode,
        tx=float(raw_intent.get("tx", 128.0)),
        ty=float(raw_intent.get("ty", 148.0)),
        direction=raw_intent.get("direction"),
        span=span,
        allow_b_item=bool(raw_intent.get("allow_b_item", True)),
        allow_bombs=bool(raw_intent.get("allow_bombs", False)),
        equip_b_item=raw_intent.get("equip_b_item"),
    )
    return Scenario(
        name=str(d.get("name", "recorded")),
        state=d.get("state"),
        power_on=bool(d.get("power_on", False)),
        boot_delay=int(d.get("boot_delay", 0)),
        randomize_rng=bool(d.get("randomize_rng", True)),
        health_half=int(d["health_half"]) if d.get("health_half") is not None else None,
        max_containers=int(d["max_containers"]) if d.get("max_containers") is not None else None,
        ram_overrides={str(k): int(v) for k, v in (d.get("ram_overrides") or {}).items()},
        max_decisions=int(d.get("max_decisions", 900)),
        end_on=tuple(d.get("end_on") or ("death", "room_clear", "exited_room")),
        initial_intent=intent,
        archetype=str(d.get("archetype", "custom")),
        primary_enemy=str(d.get("primary_enemy", "unknown")),
    )


# ---------------------------------------------------------------------------
# Cortex & Hippocampus Observability Stream (BotA-compatible viewer schema)
# ---------------------------------------------------------------------------

class TelemetryRecorder:
    """Collects frame-indexed Cortex decision/thought events and Hippocampus memory writes.

    Schema mirrors ``TrainingOfTheAgent/js/viewer/viewer.js`` so both AlgorithmicCortex
    and OllamaCortex stream thoughts, intents, notes, raw outputs, and memory writes
    into replays without changing the viewer.
    """

    def __init__(
        self,
        *,
        cortex_name: str | None = None,
        cerebellum_name: str | None = None,
    ) -> None:
        self.cortex_name = cortex_name
        self.cerebellum_name = cerebellum_name
        self.events: list[dict[str, Any]] = []

    def clear(self) -> None:
        self.events.clear()

    def record_cortex(
        self,
        *,
        frame: int,
        decision: int,
        trigger: str,
        intent: Intent | Mapping[str, Any],
        level: int = 0,
        room: tuple[int, int] | list[int] | None = None,
        label: str | None = None,
        reason: str | None = None,
        thinking: str | None = None,
        notes: str | None = None,
        raw: str | None = None,
        llm: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(intent, Intent):
            it_dict = intent.to_dict()
        else:
            it_dict = dict(intent)
        if label is not None:
            it_dict["label"] = label
        if reason is not None:
            it_dict["reason"] = reason
        ev: dict[str, Any] = {
            "source": "cortex",
            "frame": int(frame),
            "decision": int(decision),
            "trigger": str(trigger),
            "level": int(level),
            "intent": it_dict,
        }
        if room is not None:
            ev["room"] = [int(room[0]), int(room[1])]
        if thinking:
            ev["thinking"] = str(thinking)
        if notes:
            ev["notes"] = str(notes)
        if raw:
            ev["raw"] = str(raw)
        if llm:
            ev["llm"] = dict(llm)
        self.events.append(ev)

    def record_hippocampus(
        self,
        *,
        frame: int,
        decision: int,
        op: str,
        summary: str,
        level: int = 0,
        room: tuple[int, int] | list[int] | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        ev: dict[str, Any] = {
            "source": "hippocampus",
            "frame": int(frame),
            "decision": int(decision),
            "op": str(op),
            "level": int(level),
            "summary": str(summary),
        }
        if room is not None:
            ev["room"] = [int(room[0]), int(room[1])]
        if data:
            ev["data"] = dict(data)
        self.events.append(ev)

    def to_dict(self) -> dict[str, Any] | None:
        if not self.events and not self.cortex_name and not self.cerebellum_name:
            return None
        return {
            "cortex": self.cortex_name,
            "cerebellum": self.cerebellum_name,
            "events": list(self.events),
        }


# ---------------------------------------------------------------------------
# Transcript I/O
# ---------------------------------------------------------------------------

def build_transcript(
    *,
    scenario: Scenario,
    seed: int,
    actions: list[list[int]],
    result: Mapping[str, Any],
    signature: str,
    policy_name: str = "unknown",
    telemetry: Mapping[str, Any] | None = None,
    menu_swaps: list[list[Any]] | None = None,
    frame_skip: int = FRAME_SKIP,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "format": TRANSCRIPT_FORMAT,
        "harness": "loz_harness",
        "version": "0.1.0",
        "obs_version": "zobs_v1",
        "frame_skip": int(frame_skip),
        "seed": int(seed),
        "policy": str(policy_name),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scenario": scenario.to_dict(),
        "actions": [[int(a[0]), int(a[1])] for a in actions],
        "result": dict(result),
        "signature": str(signature),
    }
    if menu_swaps:
        out["menu_swaps"] = [[int(s[0]), str(s[1])] for s in menu_swaps]
    if telemetry is not None:
        out["telemetry"] = dict(telemetry)
    return out


def _auto_name(transcript: Mapping[str, Any]) -> str:
    sc = transcript.get("scenario") or {}
    res = transcript.get("result") or {}
    parts = [
        str(sc.get("name", "episode")),
        f"s{transcript.get('seed', 0)}",
        str(res.get("reason", "done")),
        time.strftime("%Y%m%d-%H%M%S"),
    ]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "-".join(p for p in parts if p))


def save_transcript(transcript: Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    """Atomically write a v1 transcript JSON to ``path`` (file path or directory)."""
    if not isinstance(transcript, Mapping) or transcript.get("format") != TRANSCRIPT_FORMAT:
        raise ValueError(f"Not a loz_harness transcript (expected format {TRANSCRIPT_FORMAT})")
    target = Path(path)
    if target.is_dir() or str(path).endswith(("/", os.sep)) or target.suffix.lower() != ".json":
        base = _auto_name(transcript)
        target = target / f"{base}.json"
        n = 1
        while target.exists():
            n += 1
            target = target.parent / f"{base}-{n}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(transcript, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, target)
    return target


def load_transcript(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and validate a v1 transcript JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != TRANSCRIPT_FORMAT:
        raise ValueError(f"{path} does not hold a loz_harness transcript (format {TRANSCRIPT_FORMAT})")
    if "scenario" not in data or "actions" not in data:
        raise ValueError(f"{path} is missing required 'scenario' or 'actions' fields")
    return data


# ---------------------------------------------------------------------------
# Deterministic Replay & Verification
# ---------------------------------------------------------------------------

@dataclass
class ReplayFrameMeta:
    frame: int
    decision: int
    buttons: int
    kind: str  # "play" | "menu" | "skip" | "init"
    link_x: int
    link_y: int
    hp_half: int
    max_hp_half: int
    level: int
    room_id: int
    in_cave: bool
    bombs: int
    keys: int
    rupees: int
    sword: int
    triforce: int

    def to_list(self) -> list[int]:
        kind_id = {"init": 0, "play": 1, "menu": 2, "skip": 3}.get(self.kind, 1)
        return [
            self.frame,
            self.decision,
            self.buttons,
            kind_id,
            self.link_x,
            self.link_y,
            self.hp_half,
            self.max_hp_half,
            self.level,
            self.room_id,
            1 if self.in_cave else 0,
            self.bombs,
            self.keys,
            self.rupees,
            self.sword,
            self.triforce,
        ]


def _extract_frame_meta(ram: np.ndarray, frame: int, decision: int, buttons: int, kind: str) -> ReplayFrameMeta:
    hp_half, max_hp_half = decode_hearts_half(ram)
    mode = int(ram[ADDR_MODE])
    return ReplayFrameMeta(
        frame=int(frame),
        decision=int(decision),
        buttons=int(buttons),
        kind=kind,
        link_x=int(ram[ADDR_OBJ_X]),
        link_y=int(ram[ADDR_OBJ_Y]),
        hp_half=hp_half,
        max_hp_half=max_hp_half,
        level=int(ram[ADDR_LEVEL]),
        room_id=int(ram[ADDR_ROOM_ID]) & 0x7F,
        in_cave=mode in (MODE_CAVE, MODE_SHORTCUT_CAVE, MODE_CELLAR),
        bombs=int(ram[ADDR_INV_BOMBS]),
        keys=int(ram[ADDR_INV_KEYS]),
        rupees=int(ram[ADDR_INV_RUPEES]),
        sword=int(ram[ADDR_INV_SWORD]),
        triforce=bin(int(ram[ADDR_INV_TRIFORCE])).count("1"),
    )


def replay_transcript(
    transcript: Mapping[str, Any] | str | os.PathLike[str],
    *,
    render: bool = False,
    on_frame: Callable[[np.ndarray | None, ReplayFrameMeta], None] | None = None,
    include_non_play: bool = True,
) -> dict[str, Any]:
    """Deterministically replay a transcript in a fresh ``ZeldaSession``.

    Returns a verification dict ``{"ok", "signature", "expected", "reason", "expected_reason",
    "decisions", "play_frames", "total_frames"}``.
    """
    t = load_transcript(transcript) if not isinstance(transcript, Mapping) else transcript
    sc = scenario_from_dict(t["scenario"])
    seed = int(t.get("seed", 0))
    actions = t["actions"]

    sess = ZeldaSession(seed=seed, render=render)
    frame_counter = 0
    cur_decision = 0

    def _hook(buttons: int, kind: str, ram: np.ndarray, rgb: np.ndarray | None) -> None:
        nonlocal frame_counter
        if not include_non_play and kind not in ("init", "play"):
            return
        meta = _extract_frame_meta(ram, frame_counter, cur_decision, buttons, kind)
        frame_counter += 1
        if on_frame is not None:
            on_frame(rgb, meta)

    init_out = sess.reset(
        state=sc.state,
        power_on=sc.power_on,
        boot_delay=sc.boot_delay,
        randomize_rng=sc.randomize_rng,
        ram_overrides=sc.ram_overrides,
        health_half=sc.health_half,
        max_containers=sc.max_containers,
        seed=seed,
        intent=sc.initial_intent,
    )
    pr0 = init_out.privileged.probe
    prev_loc = (int(pr0[10]), int(pr0[11]), int(pr0[12]))
    init_grid = init_out.obs["grid"].copy()
    init_exits = init_out.obs["exits"].copy()
    start_state_bytes = sess.game.save_state()
    init_ram = sess.game.ram()
    init_rgb = sess.game.screen() if render else None
    _hook(0, "init", init_ram, init_rgb)

    swaps_by_idx: dict[int, list[str]] = {}
    for entry in t.get("menu_swaps") or ():
        swaps_by_idx.setdefault(int(entry[0]), []).append(str(entry[1]))

    last_reason = "none"
    for idx, act in enumerate(actions):
        cur_decision = idx + 1
        for item_name in swaps_by_idx.get(idx, ()):
            sess.equip_item(
                item_name,
                via_menu=True,
                frame_hook=_hook if (render or on_frame is not None) else None,
            )
        out: StepOutcome = sess.step_15hz(
            int(act[0]),
            int(act[1]),
            intent=sc.initial_intent,
            frame_hook=_hook if (render or on_frame is not None) else None,
        )
        term, trunc, reason_idx = _evaluate_end(
            out,
            sc,
            sess.episode_decisions,
            intent=sc.initial_intent,
            prev_loc=prev_loc,
            init_grid=init_grid,
            init_exits=init_exits,
        )
        pr = out.privileged.probe
        prev_loc = (int(pr[10]), int(pr[11]), int(pr[12]))
        if term or trunc:
            last_reason = REASONS[reason_idx]
            break

    end_state_bytes = sess.game.save_state()
    final_sig = state_signature(sess.game.ram(), sess.episode_play_frames, sess.episode_decisions)
    expected_sig = str(t.get("signature", ""))
    expected_reason = str((t.get("result") or {}).get("reason", ""))
    reason_matches = (
        not expected_reason
        or last_reason == expected_reason
        or (expected_reason in ("running", "goal_reached") and last_reason == "none")
    )
    ok = (not expected_sig or final_sig == expected_sig) and reason_matches
    return {
        "ok": bool(ok),
        "signature": final_sig,
        "expected": expected_sig,
        "reason": last_reason,
        "expected_reason": expected_reason,
        "decisions": int(sess.episode_decisions),
        "play_frames": int(sess.episode_play_frames),
        "total_frames": int(sess.episode_total_frames),
        "_start_state": start_state_bytes,
        "_end_state": end_state_bytes,
    }


def verify(transcript: Mapping[str, Any] | str | os.PathLike[str]) -> dict[str, Any]:
    """Verify a transcript replays identically to its recorded signature and end reason."""
    res = replay_transcript(transcript, render=False)
    res.pop("_start_state", None)
    res.pop("_end_state", None)
    return res


# ---------------------------------------------------------------------------
# Zero-Rust-Edit NES APU Audio Synthesis via ``triforce._native.ReplayPlayer``
# ---------------------------------------------------------------------------

NES_FPS = 60.0988
DEFAULT_AUDIO_RATE = 44100


def _leb128(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_tfreplay_v8(
    start_state: bytes,
    end_state: bytes,
    buttons: list[int],
) -> bytes:
    """Pack an embedded-start TFREPLAY v8 buffer accepted directly by ``triforce._native.ReplayPlayer``."""
    n_frames = len(buttons)
    rom_sha1 = end_state[10:30]
    if len(rom_sha1) != 20:
        raise ValueError("Invalid TFZSTATE header: cannot extract 20-byte ROM SHA-1")

    # Section 1: META
    meta_bytes = b"{}"
    # Section 2: SOURCE (empty for SOURCE_EMBEDDED = 2)
    source_bytes = b""
    # Section 3: INPUTS (RLE (buttons: u8, varint count))
    inputs_buf = bytearray()
    run_count = 0
    if buttons:
        cur = buttons[0] & 0xFF
        length = 1
        for b in buttons[1:]:
            b &= 0xFF
            if b == cur:
                length += 1
            else:
                inputs_buf.append(cur)
                inputs_buf.extend(_leb128(length))
                run_count += 1
                cur = b
                length = 1
        inputs_buf.append(cur)
        inputs_buf.extend(_leb128(length))
        run_count += 1
    inputs_bytes = bytes(inputs_buf)

    # Section 6: STATES (kind 0 = START at frame 0, kind 1 = END at frame n_frames)
    states_buf = bytearray()
    for dframe, kind, blob in ((0, 0, start_state), (n_frames, 1, end_state)):
        states_buf.extend(_leb128(dframe))
        states_buf.append(kind)
        states_buf.extend(struct.pack("<H", 0xFFFF))        # step = none
        states_buf.extend(b"\x00\x00\x00")                  # granted
        states_buf.extend(b"\x00\x00\x00")                  # route_granted
        states_buf.extend(_leb128(0))                       # edits = 0
        states_buf.extend(struct.pack("<I", len(blob)))
        states_buf.extend(blob)
    states_bytes = bytes(states_buf)

    sections = [
        (1, 1, 0, meta_bytes),
        (2, 0, 0, source_bytes),
        (3, run_count, n_frames, inputs_bytes),
        (4, 0, 0, b""),
        (5, 0, 0, b""),
        (6, 2, n_frames, states_bytes),
        (7, 0, 0, b""),
    ]

    header_len = 48
    entry_len = 32
    offset = header_len + len(sections) * entry_len

    out = bytearray()
    out.extend(b"TFREPLAY")
    out.extend(struct.pack("<IIBBH", 8, n_frames, 0, 2, len(sections)))
    out.extend(rom_sha1)
    out.extend(struct.pack("<Q", 0))

    for kind, count, last_frame, payload in sections:
        out.extend(struct.pack("<HHIIIQQ", kind, 0, count, last_frame, 0, offset, len(payload)))
        offset += len(payload)
    for _, _, _, payload in sections:
        out.extend(payload)
    return bytes(out)


def synthesize_audio_wav(
    start_state: bytes,
    end_state: bytes,
    buttons: list[int],
    *,
    sample_rate: int = DEFAULT_AUDIO_RATE,
    music: bool = True,
    effects: bool = True,
    heart_beep: bool = True,
    prepend_init_frame_silence: bool = True,
) -> bytes:
    """Synthesize authentic NES Zelda 1 APU audio as a 16-bit mono WAV via ``ReplayPlayer``.

    Prepends 1 frame (~16.6 ms) of silence when ``prepend_init_frame_silence=True`` so audio
    time ``t = curFrame / 60.0988`` aligns sample-accurately with frame 0 (the pre-input init frame).
    """
    native = load_native()
    if not buttons:
        pcm = np.zeros(int(round(sample_rate / NES_FPS)), dtype=np.int16)
    else:
        tfreplay = _encode_tfreplay_v8(start_state, end_state, buttons)
        player = native.ReplayPlayer(tfreplay)
        player.set_mix(music=music, effects=effects, heart_beep=heart_beep)
        player.set_sound(float(sample_rate), split=False)
        player.step(len(buttons), render=False)
        samples = np.asarray(player.audio(), dtype=np.float32)
        if prepend_init_frame_silence:
            pad = np.zeros(int(round(sample_rate / NES_FPS)), dtype=np.float32)
            samples = np.concatenate([pad, samples], axis=0)
        pcm = np.clip(np.round(samples * 32767.0), -32768.0, 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
