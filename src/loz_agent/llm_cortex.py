"""Ollama-backed Local LLM ``Cortex v2`` (Layer 2) for *The Learning of Zelda*.

Plugs directly behind the ``Cortex`` protocol in ``cortex.py`` (``reset()`` / ``plan(snapshot, trigger)``),
consuming strictly Vision-fair ``HippocampusSnapshot`` state (pure-geometry landmarks, persistent
multi-layer world graph, closed decision outcomes, and 2D ASCII maps) and compiling validated
discriminated-union JSON actions into grounded ``Intent`` objects for ``ControlNet`` (Layer 1).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import base64
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Mapping, Protocol, Sequence
import urllib.error
import urllib.request
import zlib

import numpy as np
import yaml

from loz_harness.constants import (
    GRID_COLS,
    GRID_ROWS,
    PLAYFIELD_Y_OFFSET,
    TILE_OPEN_DOOR,
    TILE_STAIRS_CAVE,
    TILE_WALKABLE,
    TILE_WATER,
)
from loz_harness.intent import Intent, IntentMode

from .cortex import CortexDecision
from .hippocampus import (
    DOOR_DIRS,
    HippocampusSnapshot,
    ROOM_ASCII_LEGEND,
    WORLD_ASCII_LEGEND,
    WakeTrigger,
    px_to_tile,
    summarize_stalls,
    tile_to_px,
)

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "configs" / "cortex_models.yaml"

B_ITEM_CHOICES = ("none", "boomerang", "bomb", "arrow", "candle")

_OBJECTIVE_SCHEMA_PROP: dict[str, Any] = {
    "type": "string",
    "description": (
        'Your active phase objective (<= 200 chars, updated ONLY on MILESTONE_RETHINK): '
        'one sentence in the form "<what> - done when <visible fact>".'
    ),
}

_NOTES_SCHEMA_PROP: dict[str, Any] = {
    "type": "string",
    "description": (
        "How you will achieve OBJECTIVE (<= 512 chars, persisted across stateless calls): "
        "route, target coordinates/landmarks, and things to avoid. "
        "Avoid repeating transient HP, inventory, or past history already in STATE_JSON."
    ),
}


def build_response_schema(
    *,
    include_notes: bool = True,
    enable_bomb_wall: bool = True,
    passable_dirs: Sequence[str] | None = None,
    b_item_choices: Sequence[str] | None = None,
    pickup_indices: Sequence[int] | None = None,
    allow_enter_cave: bool = True,
    block_count: int | None = None,
    require_notes: bool = False,
    include_objective: bool = False,
    require_objective: bool = False,
) -> dict[str, Any]:
    """Discriminated-union (``oneOf``) JSON Schema for structured decoding.

    Placing ``reason`` first provides a concise micro-CoT before committing to ``action``.
    On ``MILESTONE_RETHINK`` turns (``include_objective=True``), ``objective`` and ``notes``
    are placed BEFORE ``action`` so the model commits its updated phase plan prior to acting.
    """
    def _variant(action_name: str, extra_props: dict[str, Any], extra_req: list[str]) -> dict[str, Any]:
        props: dict[str, Any] = {
            "reason": {"type": "string"},
        }
        req = ["reason"]
        if include_objective:
            props["objective"] = dict(_OBJECTIVE_SCHEMA_PROP)
            if require_objective:
                req.append("objective")
            if include_notes:
                props["notes"] = dict(_NOTES_SCHEMA_PROP)
                if require_notes:
                    req.append("notes")
        props["action"] = {"const": action_name}
        props.update(extra_props)
        req.extend(["action", *extra_req])
        if include_notes and not include_objective:
            props["notes"] = dict(_NOTES_SCHEMA_PROP)
            if require_notes:
                req.append("notes")
        return {
            "type": "object",
            "properties": props,
            "required": req,
            "additionalProperties": False,
        }

    b_choices = list(b_item_choices) if b_item_choices is not None else list(B_ITEM_CHOICES)
    if not b_choices:
        b_choices = ["none"]

    variants: list[dict[str, Any]] = [
        _variant(
            "combat",
            {"b_item": {"type": "string", "enum": b_choices}},
            [],
        ),
    ]

    exit_dirs = list(DOOR_DIRS) if passable_dirs is None else list(passable_dirs)
    if exit_dirs:
        variants.append(
            _variant(
                "exit_edge",
                {
                    "dir": {"type": "string", "enum": exit_dirs},
                    "span_idx": {"type": "integer", "minimum": 0, "maximum": 3},
                },
                ["dir"],
            )
        )

    if pickup_indices is None:
        variants.append(
            _variant(
                "pickup",
                {"index": {"type": "integer", "minimum": 0, "maximum": 7}},
                ["index"],
            )
        )
    elif len(pickup_indices) > 0:
        variants.append(
            _variant(
                "pickup",
                {"index": {"type": "integer", "enum": [int(i) for i in pickup_indices]}},
                ["index"],
            )
        )

    if allow_enter_cave:
        variants.append(_variant("enter_cave", {}, []))

    if block_count is None:
        variants.append(
            _variant(
                "push_block",
                {
                    "block_idx": {"type": "integer", "minimum": 0, "maximum": 7},
                    "dir": {"type": "string", "enum": list(DOOR_DIRS)},
                },
                ["block_idx", "dir"],
            )
        )
    elif block_count > 0:
        variants.append(
            _variant(
                "push_block",
                {
                    "block_idx": {"type": "integer", "minimum": 0, "maximum": min(7, int(block_count) - 1)},
                    "dir": {"type": "string", "enum": list(DOOR_DIRS)},
                },
                ["block_idx", "dir"],
            )
        )

    variants.append(
        _variant(
            "goto_tile",
            {
                "col": {"type": "integer", "minimum": 0, "maximum": GRID_COLS - 1},
                "row": {"type": "integer", "minimum": 0, "maximum": GRID_ROWS - 1},
            },
            ["col", "row"],
        )
    )
    if enable_bomb_wall:
        variants.append(
            _variant("bomb_wall", {"dir": {"type": "string", "enum": list(DOOR_DIRS)}}, ["dir"])
        )
    return {"oneOf": variants}


def _usable_b_items(snapshot: HippocampusSnapshot) -> list[str]:
    """Fair list of currently usable ``b_item`` options from visible HUD/inventory."""
    p = snapshot.player
    out = ["none"]
    if int(p.get("boomerang_tier", 0) or 0) > 0:
        out.append("boomerang")
    if int(p.get("bombs", 0) or 0) > 0:
        out.append("bomb")
    if bool(p.get("has_bow_arrows", False)) and int(p.get("rupees", 0) or 0) > 0:
        out.append("arrow")
    if int(p.get("candle_tier", 0) or 0) > 0:
        out.append("candle")
    return out


def _collectible_pickup_indices(snapshot: HippocampusSnapshot) -> list[int]:
    """Fair indices of currently collectible pickups in ``snapshot.current_pickups``."""
    return [
        idx
        for idx, pk in enumerate(snapshot.current_pickups[:8])
        if _pickup_block_reason(pk, snapshot) is None
    ]


def build_response_schema_for_snapshot(
    snapshot: HippocampusSnapshot,
    *,
    include_notes: bool = True,
    enable_bomb_wall: bool = True,
    require_notes: bool = False,
    include_objective: bool = False,
    require_objective: bool = False,
) -> dict[str, Any]:
    """Build a strictly Vision-fair JSON Schema constrained to actions currently legal in ``snapshot``."""
    rm = snapshot.current_room_mem
    passable = _passable_doors(snapshot)
    b_choices = _usable_b_items(snapshot)
    pk_indices = _collectible_pickup_indices(snapshot)
    can_enter = (
        not snapshot.in_cave
        and not snapshot.in_cellar
        and rm.cave_xy is not None
        and not rm.stairs_unreachable
    )
    blk_count = 0 if (snapshot.is_overworld or snapshot.in_cellar) else min(8, len(snapshot.current_blocks))
    can_bomb = (
        enable_bomb_wall
        and not snapshot.in_cave
        and not snapshot.in_cellar
        and int(snapshot.player.get("bombs", 0) or 0) > 0
    )
    return build_response_schema(
        include_notes=include_notes,
        enable_bomb_wall=can_bomb,
        passable_dirs=passable,
        b_item_choices=b_choices,
        pickup_indices=pk_indices,
        allow_enter_cave=can_enter,
        block_count=blk_count,
        require_notes=require_notes,
        include_objective=include_objective,
        require_objective=require_objective,
    )


# ---------------------------------------------------------------------------
# System Prompts: Arm (b-i) Vague vs Arm (b-ii) Landmark-Guided
# ---------------------------------------------------------------------------

_SHARED_SYSTEM_HEADER = (
    "You are Cortex, the strategic planner for an autonomous player in a top-down 2D action-adventure game "
    "(Overworld + Dungeons + Caves). A fast motor policy (Cerebellum) handles dodging, aiming, melee/ranged combat, "
    "and geodesic obstacle walking to your chosen target.\n"
    "Your job is room-level and world-level strategy using ONLY the provided fair state, geometric landmarks, and maps.\n\n"
)

GOAL_INSTRUCTIONS: dict[str, str] = {
    "vague": (
        "MISSION (fixed): Acquire a weapon, get the Triforce piece from Level 1, then return to START.\n\n"
    ),
    "guided": (
        "MISSION (fixed): Get the Triforce piece from Level 1, then return to START.\n"
        "WORLD HINTS: A Sword lies in the cave on your starting screen. Level 1 sits on an island across a large lake "
        "generally north of START—look for `water_lake` landmarks and a `LAKE_BRIDGE` heading west onto an island "
        "(`bridge_W` -> `island`; skip narrow `RIVER_BRIDGE` stream crossings). Inside dungeons, clearing all enemies "
        "in a room can drop keys/items or open Shutters, and the Compass marks the Triforce room `T`.\n\n"
    ),
}

_SHARED_SYSTEM_RULES = (
    "HOW THIS INTERFACE WORKS:\n"
    "- Stateless calls: Each call starts fresh with NO memory of prior reasoning—you remember ONLY `OBJECTIVE`, `NOTES`, "
    "`WORLD_MAP`, and `recent_history`.\n"
    "- `MISSION` (fixed): overall goal of the run.\n"
    '- `OBJECTIVE` (yours; change it ONLY on `MILESTONE_RETHINK`): one sentence, "<what> - done when <visible fact>".\n'
    "- `NOTES` (yours; optional on any turn, omit to keep unchanged): how you will do it—route, coordinates, things to avoid.\n"
    "- `TRIGGER` meanings: `episode_start` (run start), `room_entered` (entered a new screen/room/cave), "
    "`threat_appeared` (enemy/boss appeared), `high_value_drop` (Clock/Fairy/Heart/Bomb dropped mid-fight), "
    "`pickup_appeared` (item spawned, e.g. after clearing a room), `room_cleared` (all enemies in room defeated), "
    "`intent_completed` (previous `pickup`/`push_block`/`goto_tile` finished), `damage_spike` (took heavy damage), "
    "`stalled` (previous action made no progress—see Rule 8).\n"
    "- Landmarks: `LANDMARKS_HERE` describes features ON THIS CURRENT SCREEN (e.g., `bridge_<dir>` = a bridge at THIS "
    "screen's `<dir>` border, NOT 'travel `<dir>` to find one'; `water_lake` = large lake water here; `island` = this screen "
    "is an island). `DOORS_HERE` `landmarks=[...]` describes features already observed on the neighboring screen in that direction.\n\n"
    "Respond ONLY with a single JSON object (put concise `reason` <= 14 words FIRST; on MILESTONE_RETHINK include `objective` "
    "and `notes` BEFORE `action`):\n"
    '- {"reason":"...","action":"combat","b_item":"none|boomerang|bomb|arrow|candle"} -> Fight enemies/boss in current room '
    '(b_item optional; default "none" uses Sword; only pick a b_item you own!).\n'
    '- {"reason":"...","action":"exit_edge","dir":"N|S|W|E"} -> Leave current screen/room via a PASSABLE direction in DOORS_HERE '
    '(optional "span_idx": 0..3 when a border has multiple walkable spans).\n'
    '- {"reason":"...","action":"pickup","index":0} -> Walk onto a COLLECTIBLE pickup listed in PICKUPS_HERE.\n'
    '- {"reason":"...","action":"enter_cave"} -> Enter the cave mouth / dungeon entrance / reachable stairs listed in CAVE_HERE.\n'
    '- {"reason":"...","action":"push_block","block_idx":0,"dir":"N|S|W|E"} -> Push an interior block from BLOCKS_HERE in dir '
    '(used in cleared dungeon rooms when a SHUTTER door is closed or stairs are enclosed!).\n'
    '- {"reason":"...","action":"bomb_wall","dir":"N|S|W|E"} -> Bomb a dungeon wall (requires bombs >= 1).\n'
    '- {"reason":"...","action":"goto_tile","col":0..31,"row":0..21} -> Walk to an open `.` tile on ROOM_MAP (use for stall detours).\n'
    '- "objective": Required ONLY on `MILESTONE_RETHINK` (<= 200 chars, "<what> - done when <visible fact>"); omit on normal turns.\n'
    '- Optional "notes": How you will achieve OBJECTIVE (<= 512 chars, persisted across calls; omit to keep unchanged). '
    "Record route, target coordinates/landmarks, and things to avoid; avoid repeating transient HP, inventory, or past history already in STATE_JSON.\n\n"
    "Key Tactical & Strategic Rules:\n"
    "1. SWORD FIRST: If `sword_tier == 0`, prioritize entering the cave on your starting screen and picking up the sword immediately.\n"
    "2. CAVES: Inside a cave (`in_cave=true`), pick up any free weapon/item in PICKUPS_HERE; once collected (or if none), `exit_edge` `S`.\n"
    "3. OVERWORLD ROUTING: You do NOT need to fight every Overworld enemy—if you already have a Sword and are traveling, "
    "you may `exit_edge` straight through hostile Overworld screens (Cerebellum dodges while crossing) OR fight only if enemies "
    "block your path. At low HP (`<= 2` half-hearts), avoid unnecessary fights when a passable exit is open. "
    "Use `WORLD_MAP` (col increases East, row decreases North!), `BEARINGS`, and landmarks to navigate without looping.\n"
    "4. PICKUPS BEFORE COMBAT: If a collectible progression or survival pickup is visible in PICKUPS_HERE—Key, Map, Compass, "
    "Boomerang, Heart Container, Triforce (`room_treasure`/`triforce`), or a `high_value_drop` (Clock/Fairy/Heart/Bomb)—choose "
    "`pickup` FIRST, even if enemies are present (Cerebellum dodges while grabbing it; only fall back to `combat` if enemies "
    "block or stall the grab).\n"
    "5. DUNGEON COMBAT & PROGRESSION: Once no priority pickup is waiting in PICKUPS_HERE, in an UNCLEARED dungeon room "
    "(`enemies_total > 0`) usually choose `combat`—killing all enemies often spawns a hidden Key, Boomerang, Heart Container, "
    "or opens Shutters. Exception: in rooms that have warped you back (`warped_to_entrance`) or at low HP (`<= 2` half-hearts) "
    "when a passable exit is open, you may `exit_edge` past enemies instead of fighting. Do NOT exit the dungeon entrance `S` "
    "back to the Overworld before claiming the Triforce! Once `has_compass=true`, route toward `triforce_coord` (`T` on WORLD_MAP), "
    "unlocking LOCKED doors when `keys > 0`.\n"
    "6. PUZZLES & SHUTTERS: In a cleared dungeon room (`enemies_total == 0`) when DOORS_HERE shows a closed SHUTTER door or "
    'CAVE_HERE says "BLOCKED by blocks", use `push_block` on a block from BLOCKS_HERE (try an untried block/direction).\n'
    "7. RETURN HOME: Once `ledger.triforce_warps >= 1`, head back across the Overworld to `ledger.start_loc`!\n"
    "8. STALLED RECOVERY: Check `stalled_in_room` and `recent_history` outcomes. Do not immediately repeat the exact action "
    "that just stalled: try a different passable door or another `span_idx` if available. If obstacles block the border OR "
    "every passable exit has already stalled, use `goto_tile` to walk to an open `.` tile on `ROOM_MAP` closer to the target "
    "opening (or `combat` if enemies are body-blocking you) to clear the jam, then try `exit_edge` again."
)


def build_system_prompt(preset: str = "vague", *, custom_prompt: str | None = None) -> str:
    if custom_prompt:
        return custom_prompt
    goal = GOAL_INSTRUCTIONS.get(preset)
    if goal is None:
        raise ValueError(f"Unknown prompt_preset {preset!r}; choose from {sorted(GOAL_INSTRUCTIONS)}")
    return _SHARED_SYSTEM_HEADER + goal + _SHARED_SYSTEM_RULES


# ---------------------------------------------------------------------------
# Errors & Ollama HTTP Transport
# ---------------------------------------------------------------------------

class OllamaError(RuntimeError):
    """Raised when an LLM HTTP backend (Ollama or Gemini) fails or returns an unreadable payload."""


class LLMTransportError(OllamaError):
    """Alias for transport errors raised by local or cloud LLM backends."""


GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_DOTENV_PATH = Path(__file__).resolve().parents[2] / ".env"
BACKENDS = ("ollama", "gemini", "deepseek", "openai")


def load_dotenv_secret(
    names: Sequence[str] = ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    *,
    env_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolve an API key from ``os.environ`` or a local ``.env`` file without ever logging it."""
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    paths = list(env_paths) if env_paths is not None else [DEFAULT_DOTENV_PATH, Path.cwd() / ".env"]
    seen: set[Path] = set()
    for path in paths:
        try:
            rp = path.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        try:
            text = rp.read_text(encoding="utf-8")
        except OSError:
            continue
        parsed: dict[str, str] = {}
        for raw_line in text.splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[len("export ") :].strip()
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            parsed[k] = v
        for name in names:
            if parsed.get(name):
                return parsed[name]
    return None


def _prepare_gemini_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Convert ``build_response_schema`` into a Gemini ``responseJsonSchema`` dict."""
    def _walk(node: Any) -> Any:
        if isinstance(node, Mapping):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k == "oneOf":
                    out["anyOf"] = [_walk(x) for x in v]
                elif k == "const":
                    out["enum"] = [v]
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(x) for x in node]
        return node

    return _walk(dict(schema))


class CortexValidationError(ValueError):
    """Raised when an LLM response is invalid JSON or requests an illegal action for current state."""


def normalize_ollama_base_url(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


VISION_MODES = ("off", "on_enter", "always")


def encode_rgb_png_b64(
    rgb: np.ndarray,
    *,
    scale: int = 1,
    crop_playfield: bool = False,
) -> str:
    """Encode an ``(H, W, 3)`` uint8 RGB frame to a base64 PNG string using pure stdlib."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    if crop_playfield and arr.shape[0] > PLAYFIELD_Y_OFFSET:
        arr = arr[PLAYFIELD_Y_OFFSET:, :, :]
    sc = max(1, int(scale))
    if sc > 1:
        arr = np.repeat(np.repeat(arr, sc, axis=0), sc, axis=1)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 4)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


@dataclass(frozen=True)
class OllamaConfig:
    """Configuration for ``OllamaCortex`` (Cortex v2 — supports local Ollama and Gemini API)."""

    backend: str = "ollama"             # "ollama" | "gemini"
    model: str = "gemma4:26b"
    base_url: str | None = None
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.0
    num_ctx: int = 8192
    num_predict: int = 256
    think: bool | None = False
    thinking_level: str | None = None           # Gemini: "MINIMAL" | "LOW" | "MEDIUM" | "HIGH" | "XHIGH"
    rethink_thinking_level: str | None = None   # Gemini: thinking level on Milestone Rethink / stall think
    think_on_stall: bool = False
    max_think_stalls_per_room: int = 2
    rethink_on_milestone: bool = False
    rethink_use_think: bool = True
    think_num_predict: int = 1536
    use_format_schema: bool = True      # False for Ollama parsers (e.g. nemochonk) where `format` suppresses thinking
    can_disable_think: bool = True      # False for models that reject `think: false` (e.g. mistral-5-nano)
    timeout_s: float = 120.0
    max_retries: int = 1
    include_room_map: bool = True
    room_map_mode: str = "on_stall"     # "always" | "on_stall" | "never"
    include_world_map: bool = True
    include_notes: bool = True
    enable_bomb_wall: bool = True
    constrain_schema_actions: bool = False  # if True, prunes schema enums/variants (warning: can silently coerce dir after reason!)
    context_mode: str = "structured"    # "structured" | "minimal" | "no_outcomes"
    prompt_preset: str = "vague"        # "vague" | "guided"
    vision_mode: str = "off"            # "off" | "on_enter" | "always"
    vision_scale: int = 1               # 1 = native 256x240, 2 = 2x nearest-neighbor 512x480
    vision_crop_playfield: bool = False
    supports_vision: bool = True
    history_turns: int = 0              # 0 = stateless snapshot-per-call; >0 = rolling chat window
    keep_alive: str | None = "10m"
    system_prompt: str | None = None
    raise_on_error: bool = False
    record_trace: bool = False
    preset: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown backend {self.backend!r}; expected one of {BACKENDS}")
        if self.vision_mode not in VISION_MODES:
            raise ValueError(f"Unknown vision_mode {self.vision_mode!r}; expected one of {VISION_MODES}")
        if self.vision_mode != "off" and not self.supports_vision:
            raise ValueError(
                f"Model {self.model!r} is marked supports_vision=false in cortex_models.yaml; "
                "cannot enable vision_mode != 'off'."
            )

    def resolved_base_url(self) -> str:
        if self.backend == "gemini":
            return (self.base_url or GEMINI_DEFAULT_BASE_URL).strip().rstrip("/")
        if self.backend == "deepseek":
            return (self.base_url or DEEPSEEK_DEFAULT_BASE_URL).strip().rstrip("/")
        if self.backend == "openai":
            return (self.base_url or OPENAI_DEFAULT_BASE_URL).strip().rstrip("/")
        return normalize_ollama_base_url(self.base_url)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "base_url": self.resolved_base_url(),
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "think": self.think,
            "thinking_level": self.thinking_level,
            "rethink_thinking_level": self.rethink_thinking_level,
            "think_on_stall": self.think_on_stall,
            "rethink_on_milestone": bool(self.rethink_on_milestone),
            "rethink_use_think": bool(self.rethink_use_think),
            "use_format_schema": bool(self.use_format_schema),
            "can_disable_think": bool(self.can_disable_think),
            "room_map_mode": self.room_map_mode,
            "include_world_map": self.include_world_map,
            "include_notes": self.include_notes,
            "constrain_schema_actions": bool(self.constrain_schema_actions),
            "context_mode": self.context_mode,
            "prompt_preset": self.prompt_preset,
            "vision_mode": self.vision_mode,
            "vision_scale": int(self.vision_scale),
            "vision_crop_playfield": bool(self.vision_crop_playfield),
            "supports_vision": bool(self.supports_vision),
            "history_turns": self.history_turns,
            "preset": self.preset,
        }


@dataclass(frozen=True)
class OllamaChatResult:
    content: str
    thinking: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    done_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class ChatTransport(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 30.0,
    ) -> OllamaChatResult: ...


class OllamaClient:
    """Zero-dependency HTTP client for local Ollama (``/api/chat``, ``/api/tags``)."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = normalize_ollama_base_url(base_url)
        self._no_think_models: set[str] = set()
        self._bool_only_think_models: set[str] = set()
        self._no_false_think_models: set[str] = set()

    def _request_json(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise OllamaError(f"Ollama HTTP {exc.code} at {url}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"Ollama connection failed at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned non-JSON from {url}: {body[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise OllamaError(f"Unexpected JSON type {type(parsed).__name__} from {url}")
        return parsed

    def is_alive(self, timeout_s: float = 2.0) -> bool:
        try:
            self._request_json("/api/tags", timeout_s=timeout_s)
            return True
        except OllamaError:
            return False

    def list_models(self, timeout_s: float = 5.0) -> list[str]:
        data = self._request_json("/api/tags", timeout_s=timeout_s)
        models = data.get("models") or []
        return [str(m["name"]) for m in models if isinstance(m, Mapping) and "name" in m]

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 30.0,
    ) -> OllamaChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
        }
        if format_schema is not None:
            payload["format"] = dict(format_schema)
        opts = dict(options or {})
        raw_level = opts.pop("thinking_level", None)
        if opts:
            payload["options"] = opts
        if think is not None and model not in self._no_think_models:
            if think is True and raw_level and model not in self._bool_only_think_models:
                payload["think"] = str(raw_level).strip().lower()
            elif think is False and model in self._no_false_think_models:
                payload["think"] = "low"
            else:
                payload["think"] = bool(think)
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        t0 = time.perf_counter()
        try:
            raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
        except OllamaError as exc:
            if "think" in payload and "HTTP 400" in str(exc) and "think" in str(exc).lower():
                if isinstance(payload["think"], str):
                    # Model accepts bool think but not string level (e.g. gemma4:26b rejects "low")
                    self._bool_only_think_models.add(model)
                    payload["think"] = True
                    try:
                        raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
                    except OllamaError:
                        self._no_think_models.add(model)
                        payload.pop("think", None)
                        raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
                elif payload["think"] is False:
                    # Model requires thinking enabled (e.g. mistral-5-nano only supports low/true/high/max)
                    self._no_false_think_models.add(model)
                    payload["think"] = "low"
                    try:
                        raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
                    except OllamaError:
                        self._no_think_models.add(model)
                        payload.pop("think", None)
                        raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
                else:
                    self._no_think_models.add(model)
                    payload.pop("think", None)
                    raw = self._request_json("/api/chat", payload, timeout_s=timeout_s)
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg = raw.get("message")
        if not isinstance(msg, Mapping):
            raise OllamaError(f"Ollama `/api/chat` response missing `message`: {raw}")
        return OllamaChatResult(
            content=str(msg.get("content", "")),
            thinking=str(msg.get("thinking", "")),
            prompt_tokens=int(raw.get("prompt_eval_count") or 0),
            completion_tokens=int(raw.get("eval_count") or 0),
            latency_ms=latency_ms,
            done_reason=str(raw.get("done_reason") or ""),
            raw=raw,
        )


class GeminiClient:
    """Zero-dependency REST client for the Gemini ``generateContent`` API (implements ``ChatTransport``).

    Reads the API key from ``os.environ`` or ``TheLearningOfZelda/.env`` via ``x-goog-api-key``
    header and never embeds the secret in URLs, exceptions, or logged config dicts.
    """

    _RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        base_url: str | None = None,
        env_paths: Sequence[Path] | None = None,
        max_http_retries: int = 3,
        retry_backoff_s: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self.api_key_env = str(api_key_env or "GEMINI_API_KEY")
        self._env_paths = list(env_paths) if env_paths is not None else None
        self.base_url = (base_url or GEMINI_DEFAULT_BASE_URL).strip().rstrip("/")
        self.max_http_retries = max(0, int(max_http_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        names = (self.api_key_env, "GEMINI_API_KEY", "GOOGLE_API_KEY")
        key = load_dotenv_secret(names=tuple(dict.fromkeys(names)), env_paths=self._env_paths)
        if not key:
            raise LLMTransportError(
                f"Gemini API key not found in env ({self.api_key_env}) or .env file"
            )
        self._api_key = key
        return key

    def _request_json(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        api_key = self._resolve_api_key()
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"x-goog-api-key": api_key}
        if data is not None:
            headers["Content-Type"] = "application/json"

        attempts = 1 + self.max_http_retries
        body = ""
        for attempt in range(attempts):
            req = urllib.request.Request(
                url,
                data=data,
                headers=headers,
                method="POST" if data is not None else "GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in self._RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
                    delay = self.retry_backoff_s * (2.0 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise LLMTransportError(f"Gemini HTTP {exc.code} at {url}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt + 1 < attempts:
                    delay = self.retry_backoff_s * (2.0 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise LLMTransportError(f"Gemini connection failed at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMTransportError(f"Gemini returned non-JSON from {url}: {body[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise LLMTransportError(f"Unexpected JSON type {type(parsed).__name__} from {url}")
        return parsed

    def list_models(self, timeout_s: float = 15.0) -> list[str]:
        data = self._request_json("/v1beta/models?pageSize=200", timeout_s=timeout_s)
        models = data.get("models") or []
        return [str(m["name"]) for m in models if isinstance(m, Mapping) and "name" in m]

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 60.0,
    ) -> OllamaChatResult:
        del keep_alive  # unused by Gemini REST API
        model_id = str(model).strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/") :]

        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("content", ""))
            images = msg.get("images") or ()
            if role == "system":
                if text:
                    system_parts.append({"text": text})
                continue
            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
            for b64 in images:
                if b64:
                    parts.append({"inlineData": {"mimeType": "image/png", "data": str(b64)}})
            g_role = "model" if role == "assistant" else "user"
            contents.append({"role": g_role, "parts": parts or [{"text": ""}]})

        gen_cfg: dict[str, Any] = {}
        opts = dict(options or {})
        if "temperature" in opts and opts["temperature"] is not None:
            gen_cfg["temperature"] = float(opts["temperature"])
        if "num_predict" in opts and opts["num_predict"] is not None:
            gen_cfg["maxOutputTokens"] = int(opts["num_predict"])
        if format_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseJsonSchema"] = _prepare_gemini_json_schema(format_schema)

        raw_level = opts.get("thinking_level")
        if raw_level:
            lvl = str(raw_level).strip().upper()
            t_cfg: dict[str, Any] = {"thinkingLevel": lvl}
            if think is True or lvl not in ("MINIMAL", "OFF", "NONE"):
                t_cfg["includeThoughts"] = True
            gen_cfg["thinkingConfig"] = t_cfg
        elif think is False:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
        elif think is True:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "HIGH", "includeThoughts": True}

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        t0 = time.perf_counter()
        raw = self._request_json(
            f"/v1beta/models/{model_id}:generateContent",
            payload,
            timeout_s=timeout_s,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        candidates = raw.get("candidates") or []
        if not candidates or not isinstance(candidates[0], Mapping):
            raise LLMTransportError(f"Gemini response missing `candidates`: {str(raw)[:300]}")
        content_obj = candidates[0].get("content") or {}
        parts_out = content_obj.get("parts") or []
        text_chunks: list[str] = []
        think_chunks: list[str] = []
        for part in parts_out:
            if not isinstance(part, Mapping):
                continue
            pt = str(part.get("text", ""))
            if not pt:
                continue
            if part.get("thought") is True:
                think_chunks.append(pt)
            else:
                text_chunks.append(pt)

        usage = raw.get("usageMetadata") or {}
        prompt_toks = int(usage.get("promptTokenCount") or 0)
        cand_toks = int(usage.get("candidatesTokenCount") or 0)
        thought_toks = int(usage.get("thoughtsTokenCount") or 0)

        return OllamaChatResult(
            content="".join(text_chunks).strip(),
            thinking="\n".join(think_chunks).strip(),
            prompt_tokens=prompt_toks,
            completion_tokens=cand_toks + thought_toks,
            latency_ms=latency_ms,
            done_reason=str(candidates[0].get("finishReason") or ""),
            raw=raw,
        )


class OpenAICompatClient:
    """Zero-dependency REST client for OpenAI-compatible APIs (DeepSeek Flash 4.1, OpenAI, etc.).

    Implements ``ChatTransport``, loads bearer token from ``os.environ`` or ``.env`` via
    ``Authorization: Bearer`` header (never logged), enforces JSON output via ``response_format``,
    supports DeepSeek ``thinking`` toggle + ``reasoning_content``, and retries transient 429/5xx.
    """

    _RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        base_url: str | None = None,
        env_paths: Sequence[Path] | None = None,
        max_http_retries: int = 3,
        retry_backoff_s: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self.api_key_env = str(api_key_env or "DEEPSEEK_API_KEY")
        self._env_paths = list(env_paths) if env_paths is not None else None
        self.base_url = (base_url or DEEPSEEK_DEFAULT_BASE_URL).strip().rstrip("/")
        self.max_http_retries = max(0, int(max_http_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._no_thinking_models: set[str] = set()

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        key = load_dotenv_secret(names=(self.api_key_env,), env_paths=self._env_paths)
        if not key:
            raise LLMTransportError(
                f"API key not found in env ({self.api_key_env}) or .env file"
            )
        self._api_key = key
        return key

    def _request_json(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 90.0,
    ) -> dict[str, Any]:
        api_key = self._resolve_api_key()
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Authorization": f"Bearer {api_key}"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        attempts = 1 + self.max_http_retries
        body = ""
        for attempt in range(attempts):
            req = urllib.request.Request(
                url,
                data=data,
                headers=headers,
                method="POST" if data is not None else "GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in self._RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
                    delay = self.retry_backoff_s * (2.0 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise LLMTransportError(f"OpenAI-compat HTTP {exc.code} at {url}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt + 1 < attempts:
                    delay = self.retry_backoff_s * (2.0 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise LLMTransportError(f"OpenAI-compat connection failed at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMTransportError(f"OpenAI-compat returned non-JSON from {url}: {body[:200]!r}") from exc
        if not isinstance(parsed, dict):
            raise LLMTransportError(f"Unexpected JSON type {type(parsed).__name__} from {url}")
        return parsed

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 90.0,
    ) -> OllamaChatResult:
        del keep_alive
        clean_msgs: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("content", ""))
            clean_msgs.append({"role": role, "content": text})

        opts = dict(options or {})
        payload: dict[str, Any] = {
            "model": str(model).strip(),
            "messages": clean_msgs,
            "stream": False,
        }
        if "temperature" in opts and opts["temperature"] is not None:
            payload["temperature"] = float(opts["temperature"])
        if "num_predict" in opts and opts["num_predict"] is not None:
            payload["max_tokens"] = int(opts["num_predict"])
        if format_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        if think is not None and model not in self._no_thinking_models:
            payload["thinking"] = {"type": "enabled" if think else "disabled"}
            if think is True and opts.get("thinking_level"):
                payload["reasoning_effort"] = str(opts["thinking_level"]).strip().lower()

        t0 = time.perf_counter()
        try:
            raw = self._request_json("/chat/completions", payload, timeout_s=timeout_s)
        except LLMTransportError as exc:
            if "HTTP 400" in str(exc) and ("thinking" in payload or "reasoning_effort" in payload):
                self._no_thinking_models.add(model)
                payload.pop("thinking", None)
                payload.pop("reasoning_effort", None)
                raw = self._request_json("/chat/completions", payload, timeout_s=timeout_s)
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = raw.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise LLMTransportError(f"OpenAI-compat response missing `choices`: {str(raw)[:300]}")
        msg_out = choices[0].get("message") or {}
        content = str(msg_out.get("content") or "").strip()
        thinking = str(msg_out.get("reasoning_content") or "").strip()

        usage = raw.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        comp_toks = int(usage.get("completion_tokens") or 0)

        return OllamaChatResult(
            content=content,
            thinking=thinking,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            latency_ms=latency_ms,
            done_reason=str(choices[0].get("finish_reason") or ""),
            raw=raw,
        )


def load_cortex_registry(path: str | Path | None = None) -> dict[str, Any]:
    reg_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    if not reg_path.is_file():
        return {"defaults": {}, "models": {}}
    with reg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {"defaults": {}, "models": {}}


def resolve_ollama_config(
    model_spec: str = "gemma4-26b-a4b",
    *,
    registry_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[OllamaConfig, str]:
    """Resolve preset name or raw Ollama tag into ``(OllamaConfig, cerebellum_device)``."""
    reg = load_cortex_registry(registry_path)
    defaults = dict(reg.get("defaults") or {})
    models = dict(reg.get("models") or {})

    merged: dict[str, Any] = dict(defaults)
    preset_name: str | None = None
    if model_spec in models:
        preset_name = model_spec
        entry = dict(models[model_spec] or {})
        merged["model"] = str(entry.get("model") or entry.get("ollama_model") or model_spec)
        if "backend" in entry:
            merged["backend"] = str(entry["backend"])
        for k in (
            "api_key_env",
            "base_url",
            "cerebellum_device",
            "think",
            "thinking_level",
            "rethink_thinking_level",
            "think_on_stall",
            "rethink_on_milestone",
            "rethink_use_think",
            "num_ctx",
            "num_predict",
            "think_num_predict",
            "use_format_schema",
            "can_disable_think",
            "timeout_s",
            "temperature",
            "supports_vision",
        ):
            if k in entry:
                merged[k] = entry[k]
    else:
        merged["model"] = str(model_spec)
        low_spec = str(model_spec).strip().lower()
        if low_spec.startswith(("gemini-", "models/gemini-")):
            merged["backend"] = "gemini"
        elif low_spec.startswith("deepseek"):
            merged["backend"] = "deepseek"
            merged.setdefault("api_key_env", "DEEPSEEK_API_KEY")
            merged["api_key_env"] = "DEEPSEEK_API_KEY"
            merged["supports_vision"] = False

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v

    cer_dev = str(merged.pop("cerebellum_device", "cpu"))
    cfg_fields = set(OllamaConfig.__dataclass_fields__.keys())
    clean = {k: v for k, v in merged.items() if k in cfg_fields}
    clean["preset"] = preset_name
    return OllamaConfig(**clean), cer_dev


# ---------------------------------------------------------------------------
# Fair Summarization & Prompt Builder (Supports Goal b & Goal c Ablations)
# ---------------------------------------------------------------------------

def _pickup_block_reason(pk: Mapping[str, Any], snapshot: HippocampusSnapshot) -> str | None:
    """Fair visual legality check for picking up ``pk`` right now."""
    price = int(pk.get("price", 0) or 0)
    rupees = int(snapshot.player.get("rupees", 0) or 0)
    if price > rupees:
        return f"UNAFFORDABLE (costs {price} rupees, have {rupees})"
    name = str(pk.get("name", ""))
    hp = int(snapshot.player.get("hp_half", 6))
    max_hp = int(snapshot.player.get("max_hp_half", 6))
    if name in ("heart", "fairy") and hp >= max_hp:
        return f"FULL HP ({hp}/{max_hp} half-hearts)"
    if name == "clock" and snapshot.current_enemies_total == 0:
        return "room already cleared (Clock has no enemies to freeze)"
    return None


def _passable_doors(snapshot: HippocampusSnapshot) -> list[str]:
    keys = int(snapshot.player.get("keys", 0) or 0)
    ok: list[str] = []
    for d in DOOR_DIRS:
        info = snapshot.current_doors.get(d)
        if not info or not info.get("present"):
            continue
        if info.get("open") or info.get("bombed"):
            ok.append(d)
        elif info.get("locked") and keys > 0:
            ok.append(d)
    return ok


def _summarize_doors(snapshot: HippocampusSnapshot, *, include_landmarks: bool = True) -> str:
    keys = int(snapshot.player.get("keys", 0) or 0)
    rm = snapshot.current_room_mem
    lines: list[str] = []
    for d in DOOR_DIRS:
        info = snapshot.current_doors.get(d)
        if not info or not info.get("present"):
            continue
        spans = info.get("spans") or []
        span_txt = ""
        if snapshot.is_overworld and not snapshot.in_cave and len(spans) >= 2:
            span_txt = " spans=[" + ", ".join(f"{i}:{sp[0]}..{sp[1]}" for i, sp in enumerate(spans)) + "]"

        if info.get("open") or info.get("bombed"):
            status = "PASSABLE (OPEN)"
        elif info.get("unreachable"):
            status = "BLOCKED (UNREACHABLE from current bank; water/obstacles divide this screen)"
        elif info.get("locked"):
            status = f"PASSABLE (LOCKED; can unlock, keys={keys})" if keys > 0 else "BLOCKED (LOCKED; 0 keys)"
        elif info.get("shutter"):
            status = "BLOCKED (SHUTTER; clear enemies or push block)"
        else:
            status = "BLOCKED"

        nb_desc = ""
        nb_loc = rm.links.get(d)
        if nb_loc is not None:
            nb_rm = snapshot.rooms.get(nb_loc)
            if nb_rm is not None:
                if nb_rm.state == "seen":
                    st = "unvisited"
                else:
                    v_bits = [f"{nb_rm.visit_count}x", "cleared" if nb_rm.cleared_all_enemies else "uncleared"]
                    if nb_rm.warped_to_entrance_count > 0:
                        v_bits.append(f"warped_to_entrance={nb_rm.warped_to_entrance_count}x")
                    if nb_rm.dmg_taken_total > 0:
                        v_bits.append(f"dmg={nb_rm.dmg_taken_total}")
                    if nb_rm.stalls_total > 0:
                        v_bits.append(f"stalls={nb_rm.stalls_total}")
                    st = f"visited({', '.join(v_bits)})"
                lm = ""
                if include_landmarks and nb_rm.landmarks:
                    lm = f" landmarks={list(nb_rm.landmarks)}"
                cave_tag = ""
                if include_landmarks and nb_rm.cave_visited and nb_rm.cave_kind not in ("unknown", "cave"):
                    cave_tag = f" [cave={nb_rm.cave_kind}]"
                tri = " [TRIFORCE_ICON]" if nb_rm.has_triforce_icon else ""
                nb_desc = f" -> ({nb_loc[1]},{nb_loc[2]}) {st}{tri}{cave_tag}{lm}"
        elif snapshot.in_cave and d == "S":
            nb_desc = f" -> exit cave to ({snapshot.current_loc[1]},{snapshot.current_loc[2]})"

        warn = ""
        if (
            not snapshot.is_overworld
            and not snapshot.in_cellar
            and d == "S"
            and snapshot.current_loc == snapshot.ledger.dungeon_entrance_room.get(snapshot.current_loc[0])
            and snapshot.ledger.triforce_warps == 0
        ):
            warn = " [WARNING: exits dungeon back to Overworld!]"
        bridge_tag = ""
        if snapshot.is_overworld and not snapshot.in_cave:
            lms = rm.landmarks
            is_bridge_dir = (
                f"bridge_{d}" in lms
                or (d in ("W", "E") and "bridge_EW" in lms)
                or (d in ("N", "S") and "bridge_NS" in lms)
            )
            if is_bridge_dir:
                nb_visited = nb_loc is not None and snapshot.rooms.get(nb_loc) is not None and snapshot.rooms[nb_loc].state != "seen"
                if "lake_bridge" in lms:
                    b_kind = "LAKE_BRIDGE"
                elif "island_bridge" in lms:
                    b_kind = "ISLAND_BRIDGE"
                elif "river_bridge" in lms:
                    b_kind = "RIVER_BRIDGE"
                else:
                    b_kind = "BRIDGE"
                bridge_tag = f" [{b_kind} back to visited]" if nb_visited else f" [{b_kind}]"

        stall_cnt = sum(1 for st in snapshot.stalled_in_room if st == f"EXIT:{d}" or st.startswith(f"EXIT:{d}:"))
        stall_tag = f" [STALLED x{stall_cnt} — PICK ANOTHER ACTION]" if stall_cnt > 0 else ""

        lines.append(f"  - {d}: {status}{bridge_tag}{span_txt}{nb_desc}{warn}{stall_tag}")
    return "\n".join(lines) if lines else "  (none)"


def _summarize_pickups(snapshot: HippocampusSnapshot) -> str:
    if not snapshot.current_pickups:
        return "  (none)"
    lines: list[str] = []
    for idx, pk in enumerate(snapshot.current_pickups):
        tc, tr = px_to_tile(float(pk["x"]), float(pk["y"]))
        price = int(pk.get("price", 0) or 0)
        blocked = _pickup_block_reason(pk, snapshot)
        if blocked:
            status = f"NOT COLLECTIBLE: {blocked}"
        else:
            status = "FREE" if price == 0 else f"SHOP {price}r (affordable)"
        lines.append(f"  - [{idx}] {pk['name']} @ tile({tc},{tr}) [{status}]")
    return "\n".join(lines)


def _summarize_cave(snapshot: HippocampusSnapshot) -> str:
    rm = snapshot.current_room_mem
    if snapshot.in_cave:
        return "  inside cave (exit_edge S to leave)"
    if snapshot.in_cellar:
        return "  inside cellar (walk to stairs or exit)"
    if rm.cave_xy is None:
        return "  (none)"
    tc, tr = px_to_tile(rm.cave_xy[0], rm.cave_xy[1])
    if rm.stairs_unreachable:
        return f"  stairs @ tile({tc},{tr}) [BLOCKED by blocks — use push_block first!]"
    if rm.cave_visited:
        if rm.cave_contents:
            status = f"visited {rm.cave_kind}({', '.join(rm.cave_contents[:4])})"
        else:
            status = f"visited ({rm.cave_kind})"
    else:
        status = "UNVISITED entrance/mouth"
    if not rm.cave_visited and "island" in rm.landmarks:
        status = "UNVISITED entrance/mouth ON ISLAND"
    return f"  entrance @ tile({tc},{tr}) [{status}] -> action `enter_cave`"


def _summarize_blocks(snapshot: HippocampusSnapshot) -> str:
    if snapshot.is_overworld or snapshot.in_cellar or not snapshot.current_blocks:
        return ""
    rm = snapshot.current_room_mem
    if not (rm.has_shutter or rm.stairs_unreachable):
        return ""
    lines: list[str] = []
    for idx, (r0, c0, _, _) in enumerate(snapshot.current_blocks[:8]):
        tried = sorted(d for br, bc, d in rm.pushed_blocks if (br, bc) == (r0, c0))
        tried_s = f" tried={tried}" if tried else ""
        lines.append(f"  - [{idx}] block @ tile({c0},{r0}){tried_s}")
    return "\n".join(lines)


def _summarize_enemies(snapshot: HippocampusSnapshot) -> str:
    if not snapshot.current_enemies:
        return "  (none — room clear)"
    bosses = sum(1 for e in snapshot.current_enemies if e.get("is_boss"))
    wallm = sum(1 for e in snapshot.current_enemies if e.get("is_wallmaster"))
    carriers = sum(1 for e in snapshot.current_enemies if e.get("carries_item"))
    parts = [f"{snapshot.current_enemies_total} visible"]
    if bosses:
        parts.append(f"BOSS={bosses}")
    if wallm:
        parts.append(f"Wallmasters={wallm}")
    if carriers:
        parts.append(f"carrying_item={carriers}")
    return "  " + ", ".join(parts)


def _format_bearing(from_c: int, from_r: int, to_c: int, to_r: int) -> str:
    """Pure coordinate delta from ``(from_c, from_r)`` to ``(to_c, to_r)`` (N decreases row, E increases col)."""
    dc = int(to_c) - int(from_c)
    dr = int(to_r) - int(from_r)
    if dc == 0 and dr == 0:
        return "HERE"
    bits: list[str] = []
    if dc > 0:
        bits.append(f"{dc}E")
    elif dc < 0:
        bits.append(f"{-dc}W")
    if dr > 0:
        bits.append(f"{dr}S")
    elif dr < 0:
        bits.append(f"{-dr}N")
    return ", ".join(bits)


def _summarize_bearings(snapshot: HippocampusSnapshot) -> str:
    """Fair relative bearings from current screen to already-observed graph anchors (zero unseen info)."""
    layer, cur_c, cur_r, sub = snapshot.current_loc
    if sub != "main":
        return ""
    items: list[str] = []
    if snapshot.is_overworld:
        sl = snapshot.ledger.start_loc
        if sl is not None and sl[0] == "overworld" and (sl[1], sl[2]) != (cur_c, cur_r):
            items.append(f"START({sl[1]},{sl[2]}) is {_format_bearing(cur_c, cur_r, sl[1], sl[2])}")
        for d_loc in snapshot.ledger.dungeon_entrance_ow.values():
            if d_loc[0] == "overworld" and (d_loc[1], d_loc[2]) != (cur_c, cur_r):
                items.append(f"DUNGEON({d_loc[1]},{d_loc[2]}) is {_format_bearing(cur_c, cur_r, d_loc[1], d_loc[2])}")
        for k, rm in sorted(snapshot.rooms.items()):
            if k[0] == "overworld" and k[3] == "main" and rm.state != "seen" and "lake_bridge" in rm.landmarks:
                if (k[1], k[2]) != (cur_c, cur_r):
                    items.append(f"LAKE_BRIDGE({k[1]},{k[2]}) is {_format_bearing(cur_c, cur_r, k[1], k[2])}")
                    break
    else:
        if snapshot.has_compass and snapshot.triforce_coord is not None:
            tc, tr = snapshot.triforce_coord
            if (tc, tr) != (cur_c, cur_r):
                items.append(f"TRIFORCE({tc},{tr}) is {_format_bearing(cur_c, cur_r, tc, tr)}")
        ent = snapshot.ledger.dungeon_entrance_room.get(layer)
        if ent is not None and (ent[1], ent[2]) != (cur_c, cur_r):
            items.append(f"ENTRANCE({ent[1]},{ent[2]}) is {_format_bearing(cur_c, cur_r, ent[1], ent[2])}")
    return " | ".join(items)


def build_user_prompt(
    snapshot: HippocampusSnapshot,
    trigger: WakeTrigger,
    *,
    context_mode: str = "structured",
    include_room_map: bool = True,
    room_map_mode: str = "on_stall",
    include_world_map: bool = True,
    include_notes: bool = True,
    has_image: bool = False,
    milestone_rethink: Sequence[str] | None = None,
) -> str:
    """Format ``HippocampusSnapshot`` + ``WakeTrigger`` into a structured prompt.

    Supports three clean Goal (c) context modes:
    - ``structured``: Full 3-tier memory (Macro Frontier/Landmark Index + connected WORLD_MAP
      + outcome-annotated recent_history + notes).
    - ``minimal``: Lean BotA-style context (flat compact WORLD_MAP, no Macro Frontier/Landmark
      Index, short 6-step recent_history without outcomes, current landmarks still shown).
    - ``no_outcomes``: Same as ``structured`` except ``recent_history`` omits outcome/dmg/gained.
    """
    is_minimal = context_mode == "minimal"
    strip_outcomes = context_mode in ("minimal", "no_outcomes")

    state = snapshot.to_json_dict(
        include_room_map=False,
        include_world_map=False,
        include_layer_rooms=False,
        include_macro=(not is_minimal),
        include_notes=include_notes,
        max_history=6 if is_minimal else 10,
    )
    if strip_outcomes:
        cleaned_hist = []
        for r in state.get("recent_history", []):
            r2 = {k: v for k, v in r.items() if k not in ("outcome", "loc_after", "elapsed_s", "dmg_delta", "hp_after", "gained")}
            cleaned_hist.append(r2)
        state["recent_history"] = cleaned_hist

    # Keep STATE_JSON lean (DOORS/PICKUPS/ENEMIES and top-level OBJECTIVE/NOTES are summarized cleanly above)
    state.pop("enemies", None)
    state.pop("pickups", None)
    state.pop("doors", None)
    state.pop("notes", None)
    state.pop("objective", None)

    # Sanitize equipped_b for prompt display only (NES initializes B-slot to boomerang even when unowned)
    p_state = state.get("player")
    if isinstance(p_state, dict):
        eq_b = str(p_state.get("equipped_b") or "none").strip().lower()
        if eq_b in ("boomerang", "bomb", "arrow", "candle") and eq_b not in _usable_b_items(snapshot):
            p_state = dict(p_state)
            p_state["equipped_b"] = "none"
            state["player"] = p_state

    loc = snapshot.current_loc
    island_note = " [ON ISLAND]" if "island" in snapshot.current_room_mem.landmarks else ""
    parts: list[str] = []
    if milestone_rethink:
        ev_str = ", ".join(str(e) for e in milestone_rethink)
        parts.append(
            f"MILESTONE_RETHINK (events: {ev_str}):\n"
            "Compare OBJECTIVE with MISSION and the current state. If OBJECTIVE is empty, done, or wrong, "
            'write the next `objective` ("<what> - done when <visible fact>") and update `notes` '
            "(route, coordinates, things to avoid) BEFORE choosing an action."
        )
    if include_notes:
        obj_txt = snapshot.objective if snapshot.objective else "(none yet)"
        notes_txt = snapshot.notes if snapshot.notes else "(none)"
        parts.append(f"OBJECTIVE: {obj_txt}\nNOTES: {notes_txt}")
    passable_hdr = ", ".join(_passable_doors(snapshot)) or "none"
    header_line = (
        f"TRIGGER: {trigger.value} | LOCATION: {loc[0]} col={loc[1]} row={loc[2]} ({loc[3]}){island_note} "
        f"| LANDMARKS_HERE: {list(snapshot.current_room_mem.landmarks)}"
    )
    parts.append(header_line)
    if not is_minimal:
        bearings = _summarize_bearings(snapshot)
        if bearings:
            parts.append(f"BEARINGS (from here): {bearings}")
    parts.extend([
        f"ENEMIES_HERE:\n{_summarize_enemies(snapshot)}",
        f"DOORS_HERE (PASSABLE: {passable_hdr}):\n{_summarize_doors(snapshot, include_landmarks=(not is_minimal))}",
        f"PICKUPS_HERE:\n{_summarize_pickups(snapshot)}",
        f"CAVE_HERE:\n{_summarize_cave(snapshot)}",
    ])

    blocks_txt = _summarize_blocks(snapshot)
    if blocks_txt:
        parts.append(f"BLOCKS_HERE (pushable puzzle candidates):\n{blocks_txt}")

    stalls = summarize_stalls(snapshot.stalled_in_room)
    if stalls:
        parts.append(f"STALLED_IN_ROOM: {stalls}")

    if include_world_map:
        if is_minimal and snapshot.world_ascii_compact:
            parts.append(f"WORLD_MAP (@=here T=Triforce ?=unvisited !=uncleared .=cleared):\n{snapshot.world_ascii_compact}")
        elif snapshot.world_ascii:
            parts.append(f"WORLD_MAP ({WORLD_ASCII_LEGEND}):\n{snapshot.world_ascii}")

    show_room = include_room_map and (
        room_map_mode == "always"
        or (room_map_mode == "on_stall" and trigger == WakeTrigger.STALLED)
    )
    if show_room and snapshot.room_ascii:
        parts.append(
            f"ROOM_MAP (cols 0..{GRID_COLS - 1}, rows 0..{GRID_ROWS - 1}; {ROOM_ASCII_LEGEND}):\n"
            f"{snapshot.room_ascii}"
        )

    if has_image:
        parts.append(
            "IMAGE_ATTACHED: Raw NES screenshot of the current screen is attached for visual topography, "
            "terrain, landmarks, and cave text; always verify exact passable exits against DOORS_HERE."
        )

    parts.append("STATE_JSON:\n" + json.dumps(state, separators=(",", ":")))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Strict Response Parsing & Validation -> Grounded Intent
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise CortexValidationError("empty LLM response")
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_FENCE_RE.search(text)
        if m:
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError as exc:
                raise CortexValidationError(f"invalid fenced JSON: {exc}") from exc
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise CortexValidationError(f"no JSON object found in response: {text[:160]!r}")
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise CortexValidationError(f"malformed JSON object: {exc}") from exc
    if not isinstance(obj, dict):
        raise CortexValidationError(f"expected JSON object, got {type(obj).__name__}")
    return obj


def _validate_b_item(b_item: str, snapshot: HippocampusSnapshot) -> tuple[bool, bool, str | None]:
    """Return ``(allow_b_item, allow_bombs, equip_b_item)`` validated against visible inventory."""
    b = b_item.strip().lower()
    if b in ("", "none"):
        return False, False, None
    p = snapshot.player
    if b == "boomerang":
        if int(p.get("boomerang_tier", 0)) <= 0:
            raise CortexValidationError("`b_item='boomerang'` requested but player does not own Boomerang")
        return True, False, "boomerang"
    if b == "bomb":
        if int(p.get("bombs", 0)) <= 0:
            raise CortexValidationError("`b_item='bomb'` requested but player has 0 bombs")
        return False, True, "bomb"
    if b == "arrow":
        if not bool(p.get("has_bow_arrows", False)) or int(p.get("rupees", 0)) <= 0:
            raise CortexValidationError("`b_item='arrow'` requested but player lacks Bow+Arrows or rupees")
        return True, False, "bow"
    if b == "candle":
        if int(p.get("candle_tier", 0)) <= 0:
            raise CortexValidationError("`b_item='candle'` requested but player does not own Candle")
        return True, False, "candle"
    raise CortexValidationError(f"unknown b_item {b_item!r}; must be one of {list(B_ITEM_CHOICES)}")


def parse_cortex_response(
    raw_text: str,
    snapshot: HippocampusSnapshot,
    *,
    require_objective: bool = False,
) -> CortexDecision:
    """Parse and strictly validate LLM JSON into a grounded ``CortexDecision``."""
    obj = _extract_json_object(raw_text)
    action = str(obj.get("action", "")).strip().lower()
    reason = str(obj.get("reason", "")).strip()[:160]
    notes_raw = obj.get("notes", None)
    notes = str(notes_raw).strip() if notes_raw is not None else ""
    obj_raw = obj.get("objective", None)
    objective = " ".join(str(obj_raw).strip().split())[:200] if obj_raw is not None else ""
    if require_objective and not objective:
        raise CortexValidationError(
            'MILESTONE_RETHINK requires a non-empty `objective` string ("<what> - done when <visible fact>")'
        )

    if action == "combat":
        b_item = str(obj.get("b_item", "none") or "none")
        allow_b, allow_bombs, equip = _validate_b_item(b_item, snapshot)
        return CortexDecision(
            intent=Intent.combat(allow_b_item=allow_b, allow_bombs=allow_bombs, equip_b_item=equip),
            notes=notes,
            objective=objective,
            label=f"llm_combat_{b_item}" if b_item != "none" else "llm_combat",
            reason=reason or "llm combat",
        )

    if action == "exit_edge":
        d_raw = str(obj.get("dir", "")).strip().upper()
        if d_raw not in DOOR_DIRS:
            raise CortexValidationError(f"`exit_edge` requires `dir` in {list(DOOR_DIRS)}, got {d_raw!r}")
        passable = _passable_doors(snapshot)
        if d_raw not in passable:
            raise CortexValidationError(
                f"`exit_edge` dir {d_raw!r} is NOT passable at {list(snapshot.current_loc)}; passable: {passable}"
            )
        info = snapshot.current_doors[d_raw]
        spans = info.get("spans") or []
        chosen_span: tuple[int, int] | None = None
        if spans:
            raw_si = obj.get("span_idx", None)
            if raw_si is not None:
                if isinstance(raw_si, bool) or not isinstance(raw_si, (int, float)):
                    raise CortexValidationError(f"`span_idx` must be integer, got {raw_si!r}")
                si = int(raw_si)
                if not (0 <= si < len(spans)):
                    raise CortexValidationError(f"`span_idx` {si} out of range (0..{len(spans) - 1})")
                chosen_span = (int(spans[si][0]), int(spans[si][1]))
            else:
                # Default to span closest to Link's current position
                px = float(snapshot.player.get("x", 128.0))
                py = float(snapshot.player.get("y", 148.0))
                lc, lr = px_to_tile(px, py)
                coord = lc if d_raw in ("N", "S") else lr
                best_sp = min(spans, key=lambda sp: abs(0.5 * (sp[0] + sp[1]) - coord))
                chosen_span = (int(best_sp[0]), int(best_sp[1]))
        return CortexDecision(
            intent=Intent.exit_edge(d_raw, span=chosen_span),
            notes=notes,
            objective=objective,
            label=f"llm_exit_{d_raw}",
            reason=reason or f"exit {d_raw}",
        )

    if action == "pickup":
        raw_idx = obj.get("index", None)
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, float)):
            raise CortexValidationError(f"`pickup` requires integer `index`, got {raw_idx!r}")
        idx = int(raw_idx)
        n_pk = len(snapshot.current_pickups)
        if not (0 <= idx < n_pk):
            raise CortexValidationError(f"`pickup` index {idx} out of range (count={n_pk})")
        pk = snapshot.current_pickups[idx]
        blocked = _pickup_block_reason(pk, snapshot)
        if blocked is not None:
            raise CortexValidationError(f"`pickup` [{idx}] {pk['name']} blocked: {blocked}")
        return CortexDecision(
            intent=Intent.goto_point(float(pk["x"]), float(pk["y"])),
            notes=notes,
            objective=objective,
            label=f"llm_pickup_{pk['name']}",
            reason=reason or f"pickup {pk['name']}",
        )

    if action == "enter_cave":
        if snapshot.in_cave or snapshot.in_cellar:
            raise CortexValidationError("already inside a cave/cellar; use `exit_edge` S to leave")
        rm = snapshot.current_room_mem
        if rm.cave_xy is None:
            raise CortexValidationError("no visible cave/dungeon entrance or stairs on this screen")
        if rm.stairs_unreachable:
            raise CortexValidationError("stairs are blocked by interior blocks; use `push_block` first")
        return CortexDecision(
            intent=Intent.goto_point(float(rm.cave_xy[0]), float(rm.cave_xy[1])),
            notes=notes,
            objective=objective,
            label="llm_enter_cave",
            reason=reason or "enter cave/dungeon",
        )

    if action == "push_block":
        if snapshot.is_overworld or snapshot.in_cellar:
            raise CortexValidationError("`push_block` is only valid in dungeon rooms")
        raw_bi = obj.get("block_idx", None)
        if isinstance(raw_bi, bool) or not isinstance(raw_bi, (int, float)):
            raise CortexValidationError(f"`push_block` requires integer `block_idx`, got {raw_bi!r}")
        bi = int(raw_bi)
        if not (0 <= bi < len(snapshot.current_blocks)):
            raise CortexValidationError(f"`block_idx` {bi} out of range (count={len(snapshot.current_blocks)})")
        d_raw = str(obj.get("dir", "")).strip().upper()
        if d_raw not in DOOR_DIRS:
            raise CortexValidationError(f"`push_block` requires `dir` in {list(DOOR_DIRS)}, got {d_raw!r}")
        _, _, bx, by = snapshot.current_blocks[bi]
        return CortexDecision(
            intent=Intent.push_block(bx, by, d_raw),
            notes=notes,
            objective=objective,
            label=f"llm_push_{bi}_{d_raw}",
            reason=reason or f"push block {bi} {d_raw}",
        )

    if action == "bomb_wall":
        if snapshot.in_cave or snapshot.in_cellar:
            raise CortexValidationError("cannot bomb walls inside a cave/cellar")
        if int(snapshot.player.get("bombs", 0)) <= 0:
            raise CortexValidationError("`bomb_wall` requires bombs >= 1 (have 0)")
        d_raw = str(obj.get("dir", "")).strip().upper()
        if d_raw not in DOOR_DIRS:
            raise CortexValidationError(f"`bomb_wall` requires `dir` in {list(DOOR_DIRS)}, got {d_raw!r}")
        wall_targets = {
            "N": (128.0, 92.0),
            "S": (128.0, 200.0),
            "W": (36.0, 144.0),
            "E": (220.0, 144.0),
        }
        tx, ty = wall_targets[d_raw]
        return CortexDecision(
            intent=Intent.bomb_point(tx, ty, equip_b_item="bomb"),
            notes=notes,
            objective=objective,
            label=f"llm_bomb_wall_{d_raw}",
            reason=reason or f"bomb {d_raw} wall",
        )

    if action == "goto_tile":
        raw_col = obj.get("col", None)
        raw_row = obj.get("row", None)
        if (
            isinstance(raw_col, bool)
            or isinstance(raw_row, bool)
            or not isinstance(raw_col, (int, float))
            or not isinstance(raw_row, (int, float))
        ):
            raise CortexValidationError(f"`goto_tile` requires integer col/row, got ({raw_col!r}, {raw_row!r})")
        col, row = int(raw_col), int(raw_row)
        if not (0 <= col < GRID_COLS and 0 <= row < GRID_ROWS):
            raise CortexValidationError(f"`goto_tile` ({col},{row}) out of bounds [0..31]x[0..21]")
        px = float(snapshot.player.get("x", 128.0))
        py = float(snapshot.player.get("y", 148.0))
        if (col, row) == px_to_tile(px, py):
            raise CortexValidationError(f"`goto_tile` ({col},{row}) is already Link's current tile")
        if snapshot.room_grid and row < len(snapshot.room_grid) and col < len(snapshot.room_grid[row]):
            t_cls = int(snapshot.room_grid[row][col])
            has_ladder = bool(snapshot.player.get("has_ladder", False))
            walkable = t_cls in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (t_cls == TILE_WATER and has_ladder)
            if not walkable:
                raise CortexValidationError(
                    f"`goto_tile` ({col},{row}) is impassable (tile class {t_cls}); pick an open `.` floor tile"
                )
        tx, ty = tile_to_px(col, row)
        return CortexDecision(
            intent=Intent.goto_point(tx, ty),
            notes=notes,
            objective=objective,
            label=f"llm_tile_{col}_{row}",
            reason=reason or f"goto tile ({col},{row})",
        )

    raise CortexValidationError(
        f"unknown `action` {action!r}; must be one of "
        "['combat', 'exit_edge', 'pickup', 'enter_cave', 'push_block', 'bomb_wall', 'goto_tile']"
    )


# ---------------------------------------------------------------------------
# Runtime Telemetry & OllamaCortex
# ---------------------------------------------------------------------------

@dataclass
class OllamaCortexStats:
    """Cumulative runtime & quality telemetry for an ``OllamaCortex`` instance."""

    calls: int = 0
    retries: int = 0
    schema_errors: int = 0
    http_errors: int = 0
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    images_sent: int = 0
    milestone_rethinks: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    last_http_error: str = ""

    def reset(self) -> None:
        self.calls = 0
        self.retries = 0
        self.schema_errors = 0
        self.http_errors = 0
        self.fallbacks = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.images_sent = 0
        self.milestone_rethinks = 0
        self.latencies_ms.clear()
        self.last_http_error = ""

    def summary(self) -> dict[str, Any]:
        if self.latencies_ms:
            arr = np.asarray(self.latencies_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            mean = float(arr.mean())
            total_s = float(arr.sum() / 1000.0)
        else:
            p50 = p95 = mean = total_s = 0.0
        out: dict[str, Any] = {
            "calls": self.calls,
            "retries": self.retries,
            "schema_errors": self.schema_errors,
            "http_errors": self.http_errors,
            "fallbacks": self.fallbacks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "images_sent": self.images_sent,
            "milestone_rethinks": self.milestone_rethinks,
            "latency_ms_mean": round(mean, 1),
            "latency_ms_p50": round(p50, 1),
            "latency_ms_p95": round(p95, 1),
            "total_llm_s": round(total_s, 2),
        }
        if self.last_http_error:
            out["last_http_error"] = self.last_http_error
        return out


def _minimal_safe_fallback(snapshot: HippocampusSnapshot, error: str) -> CortexDecision:
    """Minimal safe fallback after retries fail (intentionally NOT BFS so LLM scores stay honest)."""
    if snapshot.current_enemies_total > 0:
        return CortexDecision(
            intent=Intent.combat(),
            label="fallback_combat",
            reason=f"fallback: {error[:60]}",
        )
    passable = _passable_doors(snapshot)
    if passable:
        return CortexDecision(
            intent=Intent.exit_edge(passable[0]),
            label=f"fallback_exit_{passable[0]}",
            reason=f"fallback: {error[:60]}",
        )
    return CortexDecision(
        intent=Intent.combat(),
        label="fallback_hold",
        reason=f"fallback: {error[:60]}",
    )


class OllamaCortex:
    """Cortex v2 — Local LLM strategic planner backed by Ollama ``/api/chat``."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        client: ChatTransport | None = None,
    ) -> None:
        self.config = config or OllamaConfig()
        if client is not None:
            self.client: ChatTransport = client
        elif self.config.backend == "gemini":
            self.client = GeminiClient(
                api_key_env=self.config.api_key_env,
                base_url=self.config.base_url,
            )
        elif self.config.backend in ("deepseek", "openai"):
            default_env = "DEEPSEEK_API_KEY" if self.config.backend == "deepseek" else "OPENAI_API_KEY"
            env_name = self.config.api_key_env if self.config.api_key_env != "GEMINI_API_KEY" else default_env
            self.client = OpenAICompatClient(
                api_key_env=env_name,
                base_url=self.config.resolved_base_url(),
            )
        else:
            self.client = OllamaClient(self.config.resolved_base_url())
        self.stats = OllamaCortexStats()
        self.trace: list[dict[str, Any]] = []
        self.last_call_meta: dict[str, Any] = {}
        self._chat_history: deque[tuple[str, str]] = deque(maxlen=max(0, int(self.config.history_turns)))

    @property
    def wants_vision(self) -> bool:
        """True when ``TwoLayerPolicy`` should capture a raw NES screenshot on Cortex wakes."""
        return self.config.vision_mode != "off"

    def _should_attach_image(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> bool:
        if self.config.vision_mode == "off" or snapshot.screen_rgb is None:
            return False
        if self.config.vision_mode == "always":
            return True
        # "on_enter": 1 screenshot per room/screen transition (plus stall recovery)
        return trigger in (WakeTrigger.EPISODE_START, WakeTrigger.ROOM_ENTERED, WakeTrigger.STALLED)

    def reset(self) -> None:
        self._chat_history.clear()
        self.last_call_meta = {}
        self.stats.reset()
        self.trace.clear()

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        system_prompt = build_system_prompt(
            self.config.prompt_preset,
            custom_prompt=self.config.system_prompt,
        )
        milestone_events = snapshot.milestone_events if self.config.rethink_on_milestone else ()
        use_milestone_rethink = bool(milestone_events)
        if use_milestone_rethink:
            self.stats.milestone_rethinks += 1
        req_notes = self.config.include_notes and use_milestone_rethink
        req_objective = self.config.include_notes and use_milestone_rethink
        if self.config.constrain_schema_actions:
            schema = build_response_schema_for_snapshot(
                snapshot,
                include_notes=self.config.include_notes,
                enable_bomb_wall=self.config.enable_bomb_wall,
                require_notes=req_notes,
                include_objective=req_objective,
                require_objective=req_objective,
            )
        else:
            schema = build_response_schema(
                include_notes=self.config.include_notes,
                enable_bomb_wall=self.config.enable_bomb_wall,
                require_notes=req_notes,
                include_objective=req_objective,
                require_objective=req_objective,
            )
        attach_img = self._should_attach_image(snapshot, trigger)
        user_prompt = build_user_prompt(
            snapshot,
            trigger,
            context_mode=self.config.context_mode,
            include_room_map=self.config.include_room_map,
            room_map_mode=self.config.room_map_mode,
            include_world_map=self.config.include_world_map,
            include_notes=self.config.include_notes,
            has_image=attach_img,
            milestone_rethink=milestone_events if use_milestone_rethink else None,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if self.config.history_turns > 0:
            for prev_u, prev_a in self._chat_history:
                messages.append({"role": "user", "content": prev_u})
                messages.append({"role": "assistant", "content": prev_a})
        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if attach_img and snapshot.screen_rgb is not None:
            user_msg["images"] = [
                encode_rgb_png_b64(
                    snapshot.screen_rgb,
                    scale=self.config.vision_scale,
                    crop_playfield=self.config.vision_crop_playfield,
                )
            ]
            self.stats.images_sent += 1
        messages.append(user_msg)

        use_stall_think = (
            self.config.think_on_stall
            and trigger == WakeTrigger.STALLED
            and len(snapshot.stalled_in_room) <= max(1, int(self.config.max_think_stalls_per_room))
        )
        use_milestone_think = use_milestone_rethink and bool(self.config.rethink_use_think)
        base_think = True if (use_stall_think or use_milestone_think) else self.config.think

        last_err = ""
        last_raw = ""
        last_thinking = ""
        last_done_reason = ""
        attempt_thinkings: list[str] = []
        last_lat_ms = 0.0
        prompt_toks = 0
        comp_toks = 0
        attempts = 1 + max(0, int(self.config.max_retries))
        call_schema = schema if self.config.use_format_schema else None

        for attempt in range(attempts):
            if attempt > 0:
                self.stats.retries += 1
            self.stats.calls += 1
            if attempt > 0:
                if base_think is True and self.config.can_disable_think:
                    call_think = False
                    call_level: str | None = None
                else:
                    call_think = base_think
                    # Downgrade rethink high/max to routine low on retry when thinking cannot be disabled
                    call_level = self.config.thinking_level or ("low" if call_think is True else None)
            else:
                call_think = base_think
                if (use_milestone_think or use_stall_think) and call_think is True and self.config.rethink_thinking_level:
                    call_level = self.config.rethink_thinking_level
                elif self.config.thinking_level:
                    call_level = self.config.thinking_level
                else:
                    call_level = None

            base_predict = max(int(self.config.num_predict), 512) if use_milestone_rethink else int(self.config.num_predict)
            call_predict = (
                max(base_predict, int(self.config.think_num_predict))
                if (call_think is True or not self.config.can_disable_think)
                else base_predict
            )
            options: dict[str, Any] = {
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
                "num_predict": call_predict,
            }
            if call_level:
                options["thinking_level"] = call_level
            try:
                res = self.client.chat(
                    model=self.config.model,
                    messages=messages,
                    format_schema=call_schema,
                    options=options,
                    think=call_think,
                    keep_alive=self.config.keep_alive,
                    timeout_s=self.config.timeout_s,
                )
            except OllamaError as exc:
                self.stats.http_errors += 1
                self.stats.last_http_error = str(exc)[:240]
                last_err = str(exc)
                if self.config.raise_on_error:
                    raise
                break

            self.stats.prompt_tokens += res.prompt_tokens
            self.stats.completion_tokens += res.completion_tokens
            self.stats.latencies_ms.append(res.latency_ms)
            last_raw = res.content
            last_done_reason = res.done_reason
            if res.thinking:
                last_thinking = res.thinking
                attempt_thinkings.append(res.thinking)
            last_lat_ms = res.latency_ms
            prompt_toks += res.prompt_tokens
            comp_toks += res.completion_tokens

            try:
                parsed = parse_cortex_response(res.content, snapshot, require_objective=req_objective)
                llm_meta: dict[str, Any] = {
                    "model": self.config.model,
                    "attempts": attempt + 1,
                    "latency_ms": round(last_lat_ms, 1),
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "has_image": bool(attach_img),
                    "requested_think": bool(call_think),
                    "used_think": bool(last_thinking),
                    "fallback": False,
                }
                if last_done_reason:
                    llm_meta["done_reason"] = last_done_reason
                if options.get("thinking_level"):
                    llm_meta["thinking_level"] = str(options["thinking_level"])
                if len(attempt_thinkings) > 1:
                    llm_meta["attempt_thinkings"] = list(attempt_thinkings)
                if use_milestone_rethink:
                    llm_meta["milestone_rethink"] = list(milestone_events)
                dec = CortexDecision(
                    intent=parsed.intent,
                    notes=parsed.notes,
                    objective=parsed.objective,
                    label=parsed.label,
                    reason=parsed.reason,
                    thinking=last_thinking,
                    raw=last_raw,
                    llm=llm_meta,
                )
                self.last_call_meta = llm_meta
                if self.config.history_turns > 0:
                    self._chat_history.append((user_prompt, res.content))
                if self.config.record_trace:
                    self.trace.append({
                        "decision_idx": snapshot.decision_idx,
                        "loc": list(snapshot.current_loc),
                        "trigger": trigger.value,
                        "raw": last_raw,
                        "label": dec.label,
                        "reason": dec.reason,
                        "llm": llm_meta,
                    })
                return dec
            except CortexValidationError as exc:
                self.stats.schema_errors += 1
                last_err = str(exc)
                if attempt + 1 < attempts:
                    truncated_empty = (
                        not res.content.strip()
                        and res.done_reason.lower() in ("length", "max_tokens")
                    )
                    if truncated_empty:
                        messages.append({
                            "role": "user",
                            "content": (
                                "Previous response ran out of tokens during reasoning before outputting JSON. "
                                "Keep your reasoning brief and respond immediately with a single valid JSON object."
                            ),
                        })
                    else:
                        messages.append({"role": "assistant", "content": res.content or "{}"})
                        messages.append({
                            "role": "user",
                            "content": (
                                f"VALIDATION ERROR: {last_err}\n"
                                "Fix your action using ONLY legal passable doors/pickups/tiles from the prompt above "
                                "and respond with a single valid JSON object."
                            ),
                        })

        self.stats.fallbacks += 1
        fb = _minimal_safe_fallback(snapshot, last_err or "unknown error")
        llm_meta = {
            "model": self.config.model,
            "attempts": attempts,
            "latency_ms": round(last_lat_ms, 1),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "has_image": bool(attach_img),
            "requested_think": bool(base_think),
            "used_think": bool(last_thinking),
            "fallback": True,
            "error": last_err[:200],
        }
        if last_done_reason:
            llm_meta["done_reason"] = last_done_reason
        if attempt_thinkings:
            llm_meta["attempt_thinkings"] = list(attempt_thinkings)
        if use_milestone_rethink:
            llm_meta["milestone_rethink"] = list(milestone_events)
        self.last_call_meta = llm_meta
        return CortexDecision(
            intent=fb.intent,
            notes=fb.notes,
            label=fb.label,
            reason=fb.reason,
            thinking=last_thinking,
            raw=last_raw,
            llm=llm_meta,
        )
