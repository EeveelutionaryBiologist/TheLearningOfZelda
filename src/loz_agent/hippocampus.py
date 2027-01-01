"""Hippocampus: strictly Vision-fair episodic spatial & world memory for The Learning of Zelda.

STRICT FAIRNESS CONTRACT (zelda1_brainstorm_and_harness.md §3.3):
- Reads ONLY fair ``zobs_v1`` observations (including ``hud_map``, which reflects the visible NES
  HUD minimap cursor + Map/Compass icons, excluded from ``ControlNet``).
- Zero access to privileged RAM (no hidden enemy HP, no RNG, no intact uncracked bomb walls,
  no invisible Bubble curse timers, no submerged/burrowed/off-screen enemies).

Key adaptations from BotA's ``bota_agent.hippocampus`` for NES Zelda 1:
1. Multi-layer persistent world graph: Overworld (``"overworld"``), Dungeon layers
   (``"dungeon@0x<row><col>"``), and Cave/Cellar sub-nodes (``"cave"`` / ``"cellar"``) are never
   wiped across transitions and reconnect cleanly on re-entry or Triforce warps.
2. Overworld split edge spans: contiguous walkable border segments along N/S/W/E are tracked so
   ``EXIT_EDGE(direction, span)`` can target the right half of a river/mountain-split border.
3. Open-door combat & delayed drops: separates ``visited`` from ``cleared_all_enemies``, adds a
   short post-clear settle window (so delayed Key/Boomerang/Heart Container spawns & shutter
   openings materialize cleanly), and wakes on ``PICKUP_APPEARED`` and mid-combat
   ``HIGH_VALUE_DROP`` (Clock, Fairy, Heart, Bomb, Room Treasure).
4. Push-block discovery: tracks interior 2x2 ``TILE_BLOCK`` metatiles and attempted pushes per
   room so Cortex can emit ``PUSH_BLOCK`` when shutters remain closed or stairs are enclosed.
5. Structured context retention: maintains an explicit ``ObjectiveLedger`` alongside BotA's
   ``recent_history`` and ``notes`` so future LLM Cortices stay on-track across long runs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping

import numpy as np

from loz_harness.constants import (
    ENEMY_AQUAMENTUS,
    ENEMY_DODONGO,
    ENEMY_DODONGO2,
    ENEMY_MANHANDLA,
    ENEMY_WALLMASTER,
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    SPRITE_PICKUP_OFFSET,
    SPRITE_WPN_BOMB,
    SPRITE_WPN_BOMB_BLAST,
    TILE_BLOCK,
    TILE_CLOSED_DOOR,
    TILE_OPEN_DOOR,
    TILE_STAIRS_CAVE,
    TILE_STATUE_ROCK,
    TILE_WALKABLE,
    TILE_WALL,
    TILE_WATER,
)
from loz_harness.intent import Intent, IntentMode

# Cardinal directions and grid deltas in (col, row) coordinates (N decreases row, E increases col)
DOOR_DIRS = ("N", "S", "W", "E")
DIR_DELTA: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "S": (0, 1),
    "W": (-1, 0),
    "E": (1, 0),
}
OPPOSITE_DIR: dict[str, str] = {"N": "S", "S": "N", "W": "E", "E": "W"}

# LocationKey = (layer, col, row, sub) where sub in ("main", "cave", "cellar")
LocationKey = tuple[str, int, int, str]

# Fair visual sprite ID -> readable item name (item_id = sprite_id - SPRITE_PICKUP_OFFSET)
ITEM_ID_NAMES: dict[int, str] = {
    0x00: "bomb",
    0x01: "wood_sword",
    0x02: "white_sword",
    0x03: "magic_sword",
    0x04: "food",
    0x05: "recorder",
    0x06: "blue_candle",
    0x07: "red_candle",
    0x08: "wood_arrow",
    0x09: "silver_arrow",
    0x0A: "bow",
    0x0B: "magic_key",
    0x0C: "raft",
    0x0D: "ladder",
    0x0F: "five_rupees",
    0x10: "wand",
    0x11: "book",
    0x12: "blue_ring",
    0x13: "red_ring",
    0x14: "power_bracelet",
    0x15: "letter",
    0x16: "compass",
    0x17: "map",
    0x18: "rupee",
    0x19: "key",
    0x1A: "heart_container",
    0x1B: "triforce",
    0x1C: "magic_shield",
    0x1D: "wood_boomerang",
    0x1E: "magic_boomerang",
    0x1F: "blue_potion",
    0x20: "red_potion",
    0x21: "clock",
    0x22: "heart",
    0x23: "fairy",
    0x3F: "room_treasure",
}

B_INDEX_TO_NAME: dict[int, str] = {
    0: "none",
    1: "boomerang",
    2: "bomb",
    3: "arrow",
    4: "candle",
    5: "recorder",
    6: "food",
    7: "potion",
    8: "wand",
}

# Fair ASCII symbols for 22x32 playfield grid
TILE_ASCII: dict[int, str] = {
    TILE_WALKABLE: ".",
    TILE_WALL: "#",
    TILE_BLOCK: "B",
    TILE_WATER: "~",
    TILE_STAIRS_CAVE: ">",
    TILE_OPEN_DOOR: "D",
    TILE_CLOSED_DOOR: "L",
    TILE_STATUE_ROCK: "S",
}

ROOM_ASCII_LEGEND = "@=Link E=enemy *=pickup $=treasure .=floor #=wall B=block ~=water >=cave/stairs D=open_door L=locked/shutter S=rock"
WORLD_ASCII_LEGEND = "@=here T=Triforce D=dungeon C=unvisited_cave c=visited_cave ==bridge ~=lake ?=unvisited !=uncleared .=cleared | edges: -/| open, L locked, S shutter"


def px_to_tile(x: float, y: float) -> tuple[int, int]:
    """Convert NES playfield pixels ``(x, y)`` to 22x32 sub-tile ``(col, row)``."""
    col = max(0, min(GRID_COLS - 1, int(x) // 8))
    row = max(0, min(GRID_ROWS - 1, (int(y) - GAMEPLAY_START_Y) // 8))
    return (col, row)


def tile_to_px(col: int, row: int) -> tuple[float, float]:
    """Convert 22x32 sub-tile ``(col, row)`` to NES playfield pixel coordinates."""
    c = max(0, min(GRID_COLS - 1, int(col)))
    r = max(0, min(GRID_ROWS - 1, int(row)))
    return (float(c * 8 + 4), float(GAMEPLAY_START_Y + r * 8 + 4))


def summarize_stalls(stalls: list[str] | tuple[str, ...]) -> list[str]:
    """Deduplicate repeated stall tags into compact ``tag (xN)`` entries (prevents ctx overflow)."""
    counts: dict[str, int] = {}
    order: list[str] = []
    for tag in stalls:
        if tag not in counts:
            order.append(tag)
            counts[tag] = 0
        counts[tag] += 1
    return [f"{t} (x{counts[t]})" if counts[t] > 1 else t for t in order]


class WakeTrigger(str, Enum):
    """Event-driven Cortex wake conditions detected strictly from fair ``zobs_v1``."""

    EPISODE_START = "episode_start"
    ROOM_ENTERED = "room_entered"
    THREAT_APPEARED = "threat_appeared"
    HIGH_VALUE_DROP = "high_value_drop"
    PICKUP_APPEARED = "pickup_appeared"
    ROOM_CLEARED = "room_cleared"
    INTENT_COMPLETED = "intent_completed"
    DAMAGE_SPIKE = "damage_spike"
    STALLED = "stalled"


@dataclass
class DecisionRecord:
    """Compact summary + closed outcome of a past Cortex decision stored in ``recent_history``."""

    decision_idx: int
    clock_s: float
    loc: LocationKey
    trigger: str
    intent_mode: str
    target_xy: tuple[float, float]
    direction: str | None = None
    label: str = ""
    notes: str = ""
    # Closed when the next WakeTrigger fires (before Cortex sees snapshot)
    outcome: str = "active"
    loc_after: LocationKey | None = None
    elapsed_s: float = 0.0
    dmg_delta: int = 0
    hp_after: int | None = None
    items_gained: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "d": self.decision_idx,
            "t": round(self.clock_s, 1),
            "loc": f"{self.loc[0]}({self.loc[1]},{self.loc[2]}:{self.loc[3]})",
            "trigger": self.trigger,
            "mode": self.intent_mode,
        }
        if self.direction:
            out["dir"] = self.direction
        if self.label:
            out["label"] = self.label
        else:
            out["target"] = [round(self.target_xy[0], 0), round(self.target_xy[1], 0)]
        out["outcome"] = self.outcome
        if self.loc_after is not None and self.loc_after != self.loc:
            out["loc_after"] = f"{self.loc_after[0]}({self.loc_after[1]},{self.loc_after[2]}:{self.loc_after[3]})"
        if self.elapsed_s > 0:
            out["elapsed_s"] = round(self.elapsed_s, 1)
        if self.dmg_delta != 0:
            out["dmg_delta"] = int(self.dmg_delta)
        if self.hp_after is not None:
            out["hp_after"] = int(self.hp_after)
        if self.items_gained:
            out["gained"] = list(self.items_gained)
        if self.notes:
            out["notes"] = self.notes
        return out


@dataclass
class RoomMemory:
    """Persistent memory for a single visited or inferred room/cave/cellar node."""

    loc: LocationKey
    state: str = "seen"  # "seen" | "visited" | "current"
    visit_count: int = 0
    saw_enemies: bool = False
    cleared_all_enemies: bool = False
    doors: dict[str, dict[str, Any]] = field(default_factory=dict)
    links: dict[str, LocationKey] = field(default_factory=dict)
    span_links: dict[tuple[str, int, int], LocationKey] = field(default_factory=dict)
    cave_xy: tuple[float, float] | None = None
    cave_target: LocationKey | None = None
    cave_visited: bool = False
    cave_kind: str = "unknown"  # "unknown" | "cave" | "shop" | "item_cave" | "empty_cave" | "dungeon" | "cellar"
    cave_contents: tuple[str, ...] = ()
    # Pure-geometry topological landmarks derived solely from fair 22x32 grid
    landmarks: tuple[str, ...] = ()
    # Candidate interior 2x2 TILE_BLOCK metatiles: (r0, c0, cx_px, cy_px)
    blocks: list[tuple[int, int, float, float]] = field(default_factory=list)
    pushed_blocks: set[tuple[int, int, str]] = field(default_factory=set)
    pickups_seen: list[dict[str, Any]] = field(default_factory=list)
    has_triforce_icon: bool = False
    has_shutter: bool = False
    has_locked_door: bool = False
    stairs_unreachable: bool = False

    # Factual per-room episodic incident counters (strictly fair HUD / transition facts)
    warped_to_entrance_count: int = 0
    dmg_taken_total: int = 0
    stalls_total: int = 0

    def to_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "loc": [self.loc[0], self.loc[1], self.loc[2], self.loc[3]],
            "state": self.state,
            "visits": self.visit_count,
            "cleared": self.cleared_all_enemies,
        }
        if self.warped_to_entrance_count > 0:
            out["warps_to_entrance"] = int(self.warped_to_entrance_count)
        if self.dmg_taken_total > 0:
            out["dmg_taken"] = int(self.dmg_taken_total)
        if self.stalls_total > 0:
            out["stalls"] = int(self.stalls_total)
        if self.landmarks:
            out["landmarks"] = list(self.landmarks)
        if self.doors:
            out["doors"] = {
                d: {
                    "open": bool(info.get("open", False)),
                    "locked": bool(info.get("locked", False)),
                    "shutter": bool(info.get("shutter", False)),
                    "bombed": bool(info.get("bombed", False)),
                    "spans": [list(sp) for sp in info.get("spans", ())],
                }
                for d, info in self.doors.items()
                if info.get("present")
            }
        if self.links:
            out["links"] = {d: [k[0], k[1], k[2], k[3]] for d, k in self.links.items()}
        if self.cave_xy is not None:
            out["cave_xy"] = [round(self.cave_xy[0], 1), round(self.cave_xy[1], 1)]
            out["cave_visited"] = self.cave_visited
            out["cave_kind"] = self.cave_kind
            if self.cave_contents:
                out["cave_contents"] = list(self.cave_contents)
        if self.has_triforce_icon:
            out["triforce_icon"] = True
        if self.has_shutter:
            out["has_shutter"] = True
        if self.stairs_unreachable:
            out["stairs_unreachable"] = True
        if self.pickups_seen:
            out["pickups"] = [
                {
                    "name": p["name"],
                    "x": p["x"],
                    "y": p["y"],
                    **({"price": p["price"]} if p.get("price", 0) > 0 else {}),
                }
                for p in self.pickups_seen
            ]
        return out


@dataclass
class ObjectiveLedger:
    """Structured long-horizon state retained explicitly for Algorithmic & LLM Cortices."""

    start_loc: LocationKey | None = None
    active_dungeon_layer: str | None = None
    dungeon_entrance_ow: dict[str, LocationKey] = field(default_factory=dict)
    dungeon_entrance_room: dict[str, LocationKey] = field(default_factory=dict)
    cleared_dungeons: set[str] = field(default_factory=set)
    triforce_rooms: dict[str, tuple[int, int]] = field(default_factory=dict)
    triforce_warps: int = 0
    has_sword_ever: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_loc": list(self.start_loc) if self.start_loc is not None else None,
            "active_dungeon_layer": self.active_dungeon_layer,
            "cleared_dungeons": sorted(self.cleared_dungeons),
            "triforce_rooms": {k: [v[0], v[1]] for k, v in self.triforce_rooms.items()},
            "triforce_warps": int(self.triforce_warps),
            "has_sword_ever": bool(self.has_sword_ever),
        }


@dataclass(frozen=True)
class HippocampusSnapshot:
    """Immutable, strictly-fair world state snapshot passed to ``Cortex.plan()``."""

    decision_idx: int
    clock_s: float
    room_elapsed_s: float
    current_loc: LocationKey
    is_overworld: bool
    in_cave: bool
    in_cellar: bool
    has_map: bool
    has_compass: bool
    triforce_coord: tuple[int, int] | None
    player: dict[str, Any]
    current_enemies: tuple[dict[str, Any], ...]
    current_enemies_total: int
    current_pickups: tuple[dict[str, Any], ...]
    current_doors: dict[str, dict[str, Any]]
    current_blocks: tuple[tuple[int, int, float, float], ...]
    current_room_mem: RoomMemory
    rooms: dict[LocationKey, RoomMemory]
    ledger: ObjectiveLedger
    active_intent: Intent | None
    recent_history: tuple[DecisionRecord, ...]
    notes: str
    stalled_in_room: tuple[str, ...]
    room_ascii: str
    world_ascii: str
    world_ascii_compact: str = ""
    room_grid: tuple[tuple[int, ...], ...] = ()
    macro_summary: dict[str, Any] = field(default_factory=dict)
    milestone_events: tuple[str, ...] = ()
    objective: str = ""
    screen_rgb: np.ndarray | None = None

    def to_json_dict(
        self,
        *,
        include_room_map: bool = True,
        include_world_map: bool = True,
        include_layer_rooms: bool = True,
        include_macro: bool = True,
        include_notes: bool = True,
        max_history: int | None = None,
    ) -> dict[str, Any]:
        """Compact JSON-serializable dict for LLM Cortex prompting and replay telemetry."""
        layer = self.current_loc[0]
        hist = self.recent_history[-max_history:] if max_history is not None else self.recent_history
        out: dict[str, Any] = {
            "d": self.decision_idx,
            "clock_s": round(self.clock_s, 1),
            "room_s": round(self.room_elapsed_s, 1),
            "loc": list(self.current_loc),
            "is_overworld": self.is_overworld,
            "in_cave": self.in_cave,
            "in_cellar": self.in_cellar,
            "has_map": self.has_map,
            "has_compass": self.has_compass,
            "triforce_coord": list(self.triforce_coord) if self.triforce_coord else None,
            "landmarks_here": list(self.current_room_mem.landmarks),
            "player": dict(self.player),
            "enemies_total": self.current_enemies_total,
            "enemies": [dict(e) for e in self.current_enemies],
            "pickups": [dict(p) for p in self.current_pickups],
            "doors": {
                d: {
                    "open": bool(info.get("open", False)),
                    "locked": bool(info.get("locked", False)),
                    "shutter": bool(info.get("shutter", False)),
                    "spans": [list(sp) for sp in info.get("spans", ())],
                }
                for d, info in self.current_doors.items()
                if info.get("present")
            },
            "ledger": self.ledger.to_dict(),
            "active_intent": self.active_intent.to_dict() if self.active_intent is not None else None,
            "recent_history": [r.to_dict() for r in hist],
            "stalled_in_room": summarize_stalls(self.stalled_in_room),
        }
        if include_macro and self.macro_summary:
            out["macro"] = self.macro_summary
        if self.milestone_events:
            out["milestone_events"] = list(self.milestone_events)
        if include_layer_rooms:
            out["layer_rooms"] = {
                f"{k[1]},{k[2]}:{k[3]}": rm.to_summary()
                for k, rm in self.rooms.items()
                if k[0] == layer
            }
        if include_notes:
            if self.objective:
                out["objective"] = self.objective
            out["notes"] = self.notes
        if include_room_map:
            out["room_ascii"] = self.room_ascii
        if include_world_map:
            out["world_ascii"] = self.world_ascii
        return out


# ---------------------------------------------------------------------------
# Fair grid & geometry helpers
# ---------------------------------------------------------------------------

def _contiguous_spans(indices: np.ndarray) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for raw in indices[1:]:
        idx = int(raw)
        if idx == prev + 1:
            prev = idx
        else:
            spans.append((start, prev))
            start = prev = idx
    spans.append((start, prev))
    return spans


def _extract_border_spans(grid: np.ndarray, direction: str) -> list[tuple[int, int]]:
    walk_set = (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE)
    if direction == "N":
        line = grid[0, :]
    elif direction == "S":
        line = grid[GRID_ROWS - 1, :]
    elif direction == "W":
        line = grid[:, 0]
    else:
        line = grid[:, GRID_COLS - 1]
    mask = np.isin(line, walk_set)
    return _contiguous_spans(np.flatnonzero(mask))


def _detect_cave_xy(grid: np.ndarray) -> tuple[float, float] | None:
    rc = np.argwhere(grid == TILE_STAIRS_CAVE)
    if rc.size == 0:
        return None
    # Aim at the TOP-CENTER of TILE_STAIRS_CAVE (e.g. (68, 72) for 0:0x77 cave rows 2..3 cols 8..9)
    # so Link walks solidly INTO the cave/dungeon entrance trigger instead of stopping 1px below it.
    r_min = int(rc[:, 0].min())
    c_mean = float(rc[:, 1].mean())
    tx = float(c_mean * 8.0)
    ty = float(GAMEPLAY_START_Y + r_min * 8.0)
    return (tx, ty)


def _detect_interior_blocks(grid: np.ndarray) -> list[tuple[int, int, float, float]]:
    """Find interior 2x2 ``TILE_BLOCK`` metatiles that have at least one walkable neighbor."""
    blocks: list[tuple[int, int, float, float]] = []
    for r0 in range(4, GRID_ROWS - 4, 2):
        for c0 in range(4, GRID_COLS - 4, 2):
            sub = grid[r0 : r0 + 2, c0 : c0 + 2]
            if not bool(np.all(sub == TILE_BLOCK)):
                continue
            # Check if at least one adjacent cell on any side is walkable (i.e. pushable/approachable)
            adj = (
                (r0 - 1, c0), (r0 - 1, c0 + 1),
                (r0 + 2, c0), (r0 + 2, c0 + 1),
                (r0, c0 - 1), (r0 + 1, c0 - 1),
                (r0, c0 + 2), (r0 + 1, c0 + 2),
            )
            has_walk = any(
                0 <= ar < GRID_ROWS and 0 <= ac < GRID_COLS and int(grid[ar, ac]) == TILE_WALKABLE
                for ar, ac in adj
            )
            if has_walk:
                # Use NES sprite top-left (c0*8, 56+r0*8) to match Link's top-left (px, py)
                # with zero horizontal/vertical bias on all 4 push faces.
                bx = float(c0 * 8)
                by = float(GAMEPLAY_START_Y + r0 * 8)
                blocks.append((r0, c0, bx, by))
    return blocks


def _reachable_tile_mask(grid: np.ndarray, link_x: float, link_y: float, has_ladder: bool) -> np.ndarray:
    """BFS flood-fill mask of tiles reachable from Link's current position on the fair 22x32 ``grid``."""
    sr = int(max(0, min(GRID_ROWS - 1, (int(link_y) - GAMEPLAY_START_Y) // 8)))
    sc = int(max(0, min(GRID_COLS - 1, int(link_x) // 8)))
    passable = (
        (grid == TILE_WALKABLE)
        | (grid == TILE_OPEN_DOOR)
        | (grid == TILE_STAIRS_CAVE)
    )
    if has_ladder:
        passable = passable | (grid == TILE_WATER)
    visited = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.bool_)
    q: deque[tuple[int, int]] = deque()
    for dr in (0, 1):
        for dc in (0, 1):
            rr, cc = sr + dr, sc + dc
            if 0 <= rr < GRID_ROWS and 0 <= cc < GRID_COLS and passable[rr, cc] and not visited[rr, cc]:
                visited[rr, cc] = True
                q.append((rr, cc))
    if not q:
        for dr in (-1, 0, 1, 2):
            for dc in (-1, 0, 1, 2):
                rr, cc = sr + dr, sc + dc
                if 0 <= rr < GRID_ROWS and 0 <= cc < GRID_COLS and passable[rr, cc] and not visited[rr, cc]:
                    visited[rr, cc] = True
                    q.append((rr, cc))
    if not q:
        visited[sr, sc] = True
        q.append((sr, sc))
    while q:
        r, c = q.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and not visited[nr, nc] and passable[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    return visited


def _span_is_reachable(reach: np.ndarray, direction: str, span: tuple[int, int]) -> bool:
    """Return True if any tile along border ``direction`` within ``span`` is in ``reach``."""
    a, b = int(span[0]), int(span[1])
    if direction == "N":
        return bool(reach[0:2, a : b + 1].any())
    if direction == "S":
        return bool(reach[GRID_ROWS - 2 : GRID_ROWS, a : b + 1].any())
    if direction == "W":
        return bool(reach[a : b + 1, 0:2].any())
    return bool(reach[a : b + 1, GRID_COLS - 2 : GRID_COLS].any())


def _are_stairs_unreachable(
    grid: np.ndarray,
    link_x: float,
    link_y: float,
    has_ladder: bool,
    *,
    reach_mask: np.ndarray | None = None,
) -> bool:
    """Return True if ``TILE_STAIRS_CAVE`` exists in ``grid`` but is BFS-unreachable from Link."""
    stairs = grid == TILE_STAIRS_CAVE
    if not bool(stairs.any()):
        return False
    reach = reach_mask if reach_mask is not None else _reachable_tile_mask(grid, link_x, link_y, has_ladder)
    return not bool((reach & stairs).any())


def extract_geometry_landmarks(
    grid: np.ndarray,
    doors: Mapping[str, Mapping[str, Any]],
    cave_xy: tuple[float, float] | None,
    *,
    is_overworld: bool,
    in_cave: bool,
    in_cellar: bool,
) -> tuple[str, ...]:
    """Derive strictly Vision-fair topological landmarks purely from the 22x32 ``grid``.

    Zero biome/sprite peeking: uses only ``TILE_WATER``, ``TILE_WALKABLE``, ``TILE_OPEN_DOOR``,
    ``TILE_STAIRS_CAVE``, and border exit spans.
    """
    if in_cave or in_cellar:
        return ()

    tags: list[str] = []
    water = grid == TILE_WATER
    walk = (grid == TILE_WALKABLE) | (grid == TILE_OPEN_DOOR) | (grid == TILE_STAIRS_CAVE)
    water_n = int(water.sum())
    water_frac = water_n / float(GRID_ROWS * GRID_COLS)

    # Measure water on the 4 outer border bands; N/S require crossing past the middle
    # so a western lake (cols 0..13) only tags water_W rather than falsely firing N/S/island
    w_n = int(water[:4, 6:26].sum())
    w_s = int(water[18:, 6:26].sum())
    w_w = int(water[:, :6].sum())
    w_e = int(water[:, 26:].sum())
    n_spans = w_n >= 36 or (int(water[:4, 6:16].sum()) >= 8 and int(water[:4, 16:26].sum()) >= 8)
    s_spans = w_s >= 36 or (int(water[18:, 6:16].sum()) >= 8 and int(water[18:, 16:26].sum()) >= 8)

    if water_n >= 12:
        tags.append("water_lake" if water_frac >= 0.20 else "water")
        sides = [
            s
            for s, cond in (("N", n_spans), ("S", s_spans), ("W", w_w >= 12), ("E", w_e >= 12))
            if cond
        ]
        if sides:
            tags.append("water_" + "".join(sides))

    # Horizontal bridge: narrow walkable band (1..4 rows) flanked by TILE_WATER above AND below
    h_bridge_cols: list[int] = []
    for c in range(GRID_COLS):
        r = 1
        found = False
        while r < GRID_ROWS - 1:
            if walk[r, c]:
                r0 = r
                while r < GRID_ROWS - 1 and walk[r, c]:
                    r += 1
                r1 = r - 1
                band_h = r1 - r0 + 1
                if 1 <= band_h <= 4:
                    above_water = bool(water[max(0, r0 - 2) : r0, c].any())
                    below_water = bool(water[r1 + 1 : min(GRID_ROWS, r1 + 3), c].any())
                    if above_water and below_water:
                        found = True
                        break
            else:
                r += 1
        if found:
            h_bridge_cols.append(c)

    if h_bridge_cols:
        runs = _contiguous_spans(np.asarray(h_bridge_cols, dtype=np.int32))
        for c0, c1 in runs:
            length = c1 - c0 + 1
            if length >= 3 or (length >= 2 and (c0 <= 1 or c1 >= GRID_COLS - 2)):
                if c0 <= 1 and c1 >= GRID_COLS - 2:
                    tags.append("bridge_EW")
                elif c0 <= 1:
                    tags.append("bridge_W")
                elif c1 >= GRID_COLS - 2:
                    tags.append("bridge_E")
                else:
                    tags.append("bridge_EW")
                break

    # Vertical bridge: narrow walkable band (1..4 cols) flanked by TILE_WATER left AND right
    v_bridge_rows: list[int] = []
    for r in range(GRID_ROWS):
        c = 1
        found = False
        while c < GRID_COLS - 1:
            if walk[r, c]:
                c0 = c
                while c < GRID_COLS - 1 and walk[r, c]:
                    c += 1
                c1 = c - 1
                band_w = c1 - c0 + 1
                if 1 <= band_w <= 4:
                    left_water = bool(water[r, max(0, c0 - 2) : c0].any())
                    right_water = bool(water[r, c1 + 1 : min(GRID_COLS, c1 + 3)].any())
                    if left_water and right_water:
                        found = True
                        break
            else:
                c += 1
        if found:
            v_bridge_rows.append(r)

    if v_bridge_rows:
        runs = _contiguous_spans(np.asarray(v_bridge_rows, dtype=np.int32))
        for r0, r1 in runs:
            length = r1 - r0 + 1
            if length >= 3 or (length >= 2 and (r0 <= 1 or r1 >= GRID_ROWS - 2)):
                if r0 <= 1 and r1 >= GRID_ROWS - 2:
                    tags.append("bridge_NS")
                elif r0 <= 1:
                    tags.append("bridge_N")
                elif r1 >= GRID_ROWS - 2:
                    tags.append("bridge_S")
                else:
                    tags.append("bridge_NS")
                break

    # Pure-geometry island: Overworld screen bounded by water on opposite sides (or >=3 sides)
    # with a bridge/narrow entry or single passable border
    has_bridge = any(t.startswith("bridge_") for t in tags)
    if is_overworld:
        opposite_water = (w_w >= 16 and w_e >= 16) or (n_spans and s_spans)
        three_side_water = sum(1 for cond in (n_spans, s_spans, w_w >= 12, w_e >= 12) if cond) >= 3
        present_exits = sum(1 for info in doors.values() if info.get("present"))
        if (opposite_water or three_side_water) and (has_bridge or present_exits <= 1):
            tags.append("island")

    # Distinguish large-lake/island bridges from narrow stream/river bridges purely via fair water_frac
    if is_overworld and has_bridge:
        if "water_lake" in tags:
            tags.append("lake_bridge")
        elif "island" in tags:
            tags.append("island_bridge")
        else:
            tags.append("river_bridge")

    if cave_xy is not None:
        tags.append("cave_mouth" if is_overworld else "stairs")

    for d in DOOR_DIRS:
        info = doors.get(d)
        if info and info.get("present") and len(info.get("spans", ())) >= 2:
            tags.append(f"split_border_{d}")

    # Deduplicate preserving order
    return tuple(dict.fromkeys(tags))


def render_room_ascii(
    grid: np.ndarray | None,
    link_xy: tuple[float, float],
    enemies: list[dict[str, Any]],
    pickups: list[dict[str, Any]],
) -> str:
    """Compact 22x32 ASCII map of the current room with col/row rulers (strictly fair ``zobs_v1``)."""
    if grid is None:
        return ""
    canvas = [[TILE_ASCII.get(int(grid[r, c]), "?") for c in range(GRID_COLS)] for r in range(GRID_ROWS)]
    for p in pickups:
        c = max(0, min(GRID_COLS - 1, int(p["x"]) // 8))
        r = max(0, min(GRID_ROWS - 1, (int(p["y"]) - GAMEPLAY_START_Y) // 8))
        canvas[r][c] = "$" if p["name"] == "room_treasure" else "*"
    for e in enemies:
        c = max(0, min(GRID_COLS - 1, int(e["x"]) // 8))
        r = max(0, min(GRID_ROWS - 1, (int(e["y"]) - GAMEPLAY_START_Y) // 8))
        canvas[r][c] = "E"
    lc = max(0, min(GRID_COLS - 1, int(link_xy[0]) // 8))
    lr = max(0, min(GRID_ROWS - 1, (int(link_xy[1]) - GAMEPLAY_START_Y) // 8))
    canvas[lr][lc] = "@"
    hdr = "    " + "".join(str(c % 10) for c in range(GRID_COLS))
    rows_out = [hdr] + [f"{r:02d}: " + "".join(canvas[r]) for r in range(GRID_ROWS)]
    return "\n".join(rows_out)


def _room_symbol(rm: RoomMemory, is_current: bool) -> str:
    if is_current:
        return "@"
    if rm.has_triforce_icon:
        return "T"
    if rm.state == "seen":
        return "?"
    if rm.cave_kind == "dungeon":
        return "D"
    if rm.cave_xy is not None:
        return "c" if rm.cave_visited else "C"
    if any(t.startswith("bridge_") for t in rm.landmarks):
        return "="
    if "water_lake" in rm.landmarks:
        return "~"
    if rm.cleared_all_enemies:
        return "."
    return "!"


def _edge_symbol(rm: RoomMemory | None, direction: str, nb: RoomMemory | None, opp: str) -> str:
    """Return horizontal/vertical connector char between two adjacent rooms."""
    is_vert = direction in ("N", "S")
    open_ch = "|" if is_vert else "-"
    infos = []
    if rm is not None and rm.state != "seen":
        info = rm.doors.get(direction)
        if info and info.get("present"):
            infos.append(info)
    if nb is not None and nb.state != "seen":
        info = nb.doors.get(opp)
        if info and info.get("present"):
            infos.append(info)
    if not infos:
        return " "
    if any(i.get("open") or i.get("bombed") for i in infos):
        return open_ch
    if any(i.get("locked") for i in infos):
        return "L"
    if any(i.get("shutter") for i in infos):
        return "S"
    return open_ch


def render_world_ascii_compact(
    rooms: Mapping[LocationKey, RoomMemory],
    current_loc: LocationKey,
) -> str:
    """Flat compact ASCII map (BotA-minimal style, no edge connectors or terrain landmarks)."""
    layer = current_loc[0]
    layer_nodes = {
        (k[1], k[2]): rm
        for k, rm in rooms.items()
        if k[0] == layer and k[3] == "main"
    }
    if not layer_nodes:
        return ""
    cols = [c for c, _ in layer_nodes]
    rows = [r for _, r in layer_nodes]
    c_min, c_max = min(cols), max(cols)
    r_min, r_max = min(rows), max(rows)
    lines: list[str] = [f"[{layer}] cols={c_min}..{c_max} rows={r_min}..{r_max}"]
    for r in range(r_min, r_max + 1):
        row_chars: list[str] = []
        for c in range(c_min, c_max + 1):
            rm = layer_nodes.get((c, r))
            if rm is None:
                row_chars.append(" ")
            elif (layer, c, r, "main") == current_loc:
                row_chars.append("@")
            elif rm.has_triforce_icon:
                row_chars.append("T")
            elif rm.state == "seen":
                row_chars.append("?")
            elif rm.cleared_all_enemies:
                row_chars.append(".")
            else:
                row_chars.append("!")
        lines.append(f"{r:2d}: " + "".join(row_chars))
    return "\n".join(lines)


def render_world_ascii(
    rooms: Mapping[LocationKey, RoomMemory],
    current_loc: LocationKey,
) -> str:
    """2D ASCII map of the active layer with door connectors (-/|/L/S) and geometry landmarks."""
    layer = current_loc[0]
    layer_nodes = {
        (k[1], k[2]): rm
        for k, rm in rooms.items()
        if k[0] == layer and k[3] == "main"
    }
    if not layer_nodes:
        return ""
    cols = [c for c, _ in layer_nodes]
    rows = [r for _, r in layer_nodes]
    c_min, c_max = min(cols), max(cols)
    r_min, r_max = min(rows), max(rows)
    wide = c_max >= 10
    if wide:
        hdr = "    " + "".join(f"{c:<3d}" for c in range(c_min, c_max + 1)).rstrip()
    else:
        hdr = "    " + " ".join(f"{c:d}" for c in range(c_min, c_max + 1))
    lines: list[str] = [f"[{layer}] col={c_min}..{c_max} row={r_min}..{r_max}", hdr]
    for r in range(r_min, r_max + 1):
        node_parts: list[str] = []
        for c in range(c_min, c_max + 1):
            rm = layer_nodes.get((c, r))
            if rm is None:
                node_parts.append(" ")
            else:
                node_parts.append(_room_symbol(rm, (layer, c, r, "main") == current_loc))
            if c < c_max:
                nb_e = layer_nodes.get((c + 1, r))
                e_sym = _edge_symbol(rm, "E", nb_e, "W")
                if wide:
                    node_parts.append("--" if e_sym == "-" else f"{e_sym} ")
                else:
                    node_parts.append(e_sym)
        lines.append(f"{r:2d}: " + "".join(node_parts).rstrip())
        if r < r_max:
            vert_parts: list[str] = []
            for c in range(c_min, c_max + 1):
                rm = layer_nodes.get((c, r))
                nb_s = layer_nodes.get((c, r + 1))
                vert_parts.append(_edge_symbol(rm, "S", nb_s, "N"))
                if c < c_max:
                    vert_parts.append("  " if wide else " ")
            v_line = "".join(vert_parts).rstrip()
            if v_line:
                lines.append("    " + v_line)
    return "\n".join(lines)


def build_macro_summary(
    rooms: Mapping[LocationKey, RoomMemory],
    current_loc: LocationKey,
    ledger: ObjectiveLedger,
) -> dict[str, Any]:
    """Build persistent Tier-1 macro memory (landmarks, frontiers, portals, locked/uncleared rooms).

    Contains strictly fair facts observed by ``Hippocampus`` (zero BFS routing hints or oracle).
    """
    layer = current_loc[0]
    unvisited: list[str] = []
    uncleared: list[str] = []
    locked_doors: list[str] = []
    shutter_rooms: list[str] = []
    unvisited_caves: list[str] = []
    hazard_rooms: list[str] = []
    landmarks_index: list[str] = []
    portals: list[str] = []

    for k in sorted(rooms.keys()):
        rm = rooms[k]
        if k[3] != "main":
            continue
        tag = f"({k[1]},{k[2]})"
        if k[0] == layer:
            if rm.state == "seen":
                unvisited.append(tag)
            else:
                if rm.saw_enemies and not rm.cleared_all_enemies:
                    uncleared.append(tag)
                if rm.warped_to_entrance_count > 0 or rm.dmg_taken_total >= 4:
                    h_bits: list[str] = [f"visits={rm.visit_count}"]
                    if rm.warped_to_entrance_count > 0:
                        h_bits.append(f"warped_to_entrance={rm.warped_to_entrance_count}x")
                    if rm.dmg_taken_total > 0:
                        h_bits.append(f"dmg={rm.dmg_taken_total}")
                    hazard_rooms.append(f"{tag}({','.join(h_bits)})")
                for d, info in rm.doors.items():
                    if info.get("present") and info.get("locked"):
                        locked_doors.append(f"{tag}:{d}")
                if rm.has_shutter or rm.stairs_unreachable:
                    shutter_rooms.append(tag)
                if rm.cave_xy is not None and not rm.cave_visited:
                    unvisited_caves.append(tag)
        # Keep notable geometric landmarks & portals across ALL visited screens so Overworld
        # bridges/islands/caves and dungeon entrances never scroll out of context!
        if rm.state != "seen":
            notable = [
                t for t in rm.landmarks
                if t.startswith(("bridge_", "lake_bridge", "island_bridge", "river_bridge", "island", "water_lake", "cave_mouth", "stairs"))
            ]
            if rm.cave_kind in ("cave", "shop", "item_cave", "empty_cave", "dungeon", "cellar"):
                if rm.cave_contents:
                    notable.append(f"{rm.cave_kind}({','.join(rm.cave_contents[:3])})")
                else:
                    notable.append(f"{rm.cave_kind}{'_visited' if rm.cave_visited else ''}")
            if ledger.start_loc is not None and k == ledger.start_loc:
                notable.append("START")
            if rm.has_triforce_icon:
                notable.append("TRIFORCE_ICON")
            if notable:
                entry = f"{k[0]}{tag}:[{','.join(dict.fromkeys(notable))}]"
                if rm.cave_kind == "dungeon" or (ledger.start_loc is not None and k == ledger.start_loc):
                    portals.append(entry)
                if k[0] == layer:
                    landmarks_index.append(entry)

    out: dict[str, Any] = {
        "layer": layer,
        "visited_count_layer": sum(
            1 for k, rm in rooms.items() if k[0] == layer and k[3] == "main" and rm.state != "seen"
        ),
        "unvisited_seen": unvisited[:20],
    }
    if uncleared:
        out["uncleared_rooms"] = uncleared[:12]
    if locked_doors:
        out["locked_doors"] = locked_doors[:12]
    if shutter_rooms:
        out["puzzle_or_shutter_rooms"] = shutter_rooms[:8]
    if unvisited_caves:
        out["unvisited_caves"] = unvisited_caves[:8]
    if hazard_rooms:
        out["hazard_rooms"] = hazard_rooms[:8]
    if landmarks_index:
        out["landmarks_in_layer"] = landmarks_index[:16]
    if portals:
        out["key_portals"] = portals[:8]
    return out


# ---------------------------------------------------------------------------
# Hippocampus
# ---------------------------------------------------------------------------

class Hippocampus:
    """Episodic spatial memory & event-driven wake detector over fair ``zobs_v1``."""

    def __init__(
        self,
        *,
        decisions_per_sec: float = 15.0,
        damage_spike_half_hearts: int = 2,
        stall_seconds: float = 5.0,
        combat_stall_seconds: float = 18.0,
        arrival_radius: float = 12.0,
        clear_settle_decisions: int = 6,
        max_history: int = 12,
        max_notes_chars: int = 512,
        max_objective_chars: int = 200,
    ) -> None:
        self.decisions_per_sec = float(decisions_per_sec)
        self.damage_spike_half_hearts = int(damage_spike_half_hearts)
        self.stall_decisions = max(1, int(round(stall_seconds * decisions_per_sec)))
        self.combat_stall_decisions = max(1, int(round(combat_stall_seconds * decisions_per_sec)))
        self.arrival_radius = float(arrival_radius)
        self.clear_settle_decisions = max(0, int(clear_settle_decisions))
        self.max_history = int(max_history)
        self.max_notes_chars = int(max_notes_chars)
        self.max_objective_chars = int(max_objective_chars)
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.decision_idx = 0
        self.clock_s = 0.0
        self.room_elapsed_s = 0.0
        self.current_loc: LocationKey = ("overworld", 7, 7, "main")
        self.rooms: dict[LocationKey, RoomMemory] = {}
        self.ledger = ObjectiveLedger()
        self.player: dict[str, Any] = {}
        self.current_enemies: list[dict[str, Any]] = []
        self.current_pickups: list[dict[str, Any]] = []
        self.current_doors: dict[str, dict[str, Any]] = {}
        self.current_blocks: list[tuple[int, int, float, float]] = []
        self.has_map = False
        self.has_compass = False
        self.triforce_coord: tuple[int, int] | None = None
        self.active_intent: Intent | None = None
        self.recent_history: deque[DecisionRecord] = deque(maxlen=self.max_history)
        self.objective: str = ""
        self.notes: str = ""

        # Step-to-step delta tracking
        self._last_grid: np.ndarray | None = None
        self._prev_hp_half: int | None = None
        self._damage_since_cortex: int = 0
        self._prev_enemies_total: int = 0
        self._seen_enemies_this_visit: bool = False
        self._threat_wakes_in_room: int = 0
        self._clear_settle_countdown: int = -1
        self._prev_pickup_sig: set[tuple[str, int, int]] = set()
        self._alerted_hv_drops: set[tuple[str, int, int]] = set()
        self._prev_shutter_count: int = 0
        self._prev_stairs_unreachable: bool = False
        self._prev_block_set: set[tuple[int, int]] = set()
        self._intent_start_decision: int = 0
        self._best_dist: float = float("inf")
        self._last_progress_decision: int = 0
        self._bomb_seen_since_plan: bool = False
        self._target_pickup_seen_since_plan: bool = False
        self._stalled_in_room: list[str] = []
        self.last_room_entered: bool = False
        self.bomb_live: bool = False
        self._pending_memory_events: list[dict[str, Any]] = []
        # Per-decision outcome tracking (closed before next Cortex wake)
        self._plan_clock_s: float = 0.0
        self._plan_hp_half: int = 6
        self._plan_inv: dict[str, int] = {}
        self._pending_milestone_events: list[str] = []
        self._milestone_carryover_used: bool = False
        self.last_closed_record: DecisionRecord | None = None

    _MAJOR_PROGRESSION_ITEMS: frozenset[str] = frozenset({
        "+wood_sword",
        "+white_sword",
        "+magic_sword",
        "+wood_boomerang",
        "+magic_boomerang",
        "+bow_arrows",
        "+candle",
        "+ladder",
        "+compass",
        "+heart_container",
        "+triforce",
    })

    def _record_milestone_event(self, tag: str) -> None:
        if tag and tag not in self._pending_milestone_events:
            self._pending_milestone_events.append(tag)

    def _collect_major_item_milestones(self) -> None:
        for item in self._compute_items_gained():
            if item in self._MAJOR_PROGRESSION_ITEMS:
                self._record_milestone_event(f"gained:{item}")

    def _current_inv_state(self) -> dict[str, int]:
        return {
            "sword_tier": int(self.player.get("sword_tier", 0)),
            "keys": int(self.player.get("keys", 0)),
            "bombs": int(self.player.get("bombs", 0)),
            "max_hp_half": int(self.player.get("max_hp_half", 6)),
            "boomerang_tier": int(self.player.get("boomerang_tier", 0)),
            "has_bow_arrows": int(bool(self.player.get("has_bow_arrows", False))),
            "candle_tier": int(self.player.get("candle_tier", 0)),
            "has_ladder": int(bool(self.player.get("has_ladder", False))),
            "has_map": int(bool(self.has_map)),
            "has_compass": int(bool(self.has_compass)),
            "triforce_warps": int(self.ledger.triforce_warps),
        }

    def _compute_items_gained(self) -> tuple[str, ...]:
        if not self._plan_inv:
            return ()
        now = self._current_inv_state()
        gained: list[str] = []
        if now["sword_tier"] > self._plan_inv.get("sword_tier", 0):
            names = {1: "wood_sword", 2: "white_sword", 3: "magic_sword"}
            gained.append("+" + names.get(now["sword_tier"], "sword"))
        if now["keys"] > self._plan_inv.get("keys", 0):
            gained.append(f"+key(x{now['keys'] - self._plan_inv['keys']})" if now["keys"] - self._plan_inv["keys"] > 1 else "+key")
        if now["bombs"] > self._plan_inv.get("bombs", 0):
            gained.append(f"+bombs({now['bombs'] - self._plan_inv['bombs']})")
        if now["max_hp_half"] > self._plan_inv.get("max_hp_half", 6):
            gained.append("+heart_container")
        if now["boomerang_tier"] > self._plan_inv.get("boomerang_tier", 0):
            gained.append("+magic_boomerang" if now["boomerang_tier"] >= 2 else "+wood_boomerang")
        if now["has_bow_arrows"] > self._plan_inv.get("has_bow_arrows", 0):
            gained.append("+bow_arrows")
        if now["candle_tier"] > self._plan_inv.get("candle_tier", 0):
            gained.append("+candle")
        if now["has_ladder"] > self._plan_inv.get("has_ladder", 0):
            gained.append("+ladder")
        if now["has_map"] > self._plan_inv.get("has_map", 0):
            gained.append("+map")
        if now["has_compass"] > self._plan_inv.get("has_compass", 0):
            gained.append("+compass")
        if now["triforce_warps"] > self._plan_inv.get("triforce_warps", 0):
            gained.append("+triforce")
        return tuple(gained)

    def _close_last_decision(
        self,
        trigger: WakeTrigger,
        *,
        triforce_warped: bool = False,
        warped_to_entrance: bool = False,
    ) -> None:
        """Close the most recent ``DecisionRecord`` with its observed outcome before waking Cortex."""
        if not self.recent_history:
            return
        rec = self.recent_history[-1]
        if rec.outcome != "active":
            return
        elapsed = max(0.0, self.clock_s - self._plan_clock_s)
        hp_now = int(self.player.get("hp_half", self._plan_hp_half))
        dmg_delta = int(self._plan_hp_half - hp_now)
        gained = self._compute_items_gained()
        loc = self.current_loc

        if triforce_warped:
            outcome = f"triforce_warp->({loc[1]},{loc[2]})"
        elif warped_to_entrance:
            outcome = f"warped_to_entrance({loc[1]},{loc[2]})"
        elif trigger == WakeTrigger.ROOM_ENTERED:
            if loc[3] in ("cave", "cellar"):
                outcome = f"entered_{loc[3]}({loc[1]},{loc[2]})"
            elif loc[0] != rec.loc[0] and loc[0].startswith("dungeon@"):
                outcome = f"entered_dungeon({loc[0]})"
            elif loc[0] != rec.loc[0]:
                outcome = f"exited_to_{loc[0]}({loc[1]},{loc[2]})"
            else:
                outcome = f"moved_to({loc[1]},{loc[2]})"
        elif trigger == WakeTrigger.ROOM_CLEARED:
            outcome = "room_cleared"
        elif trigger == WakeTrigger.INTENT_COMPLETED:
            if gained:
                outcome = "collected:" + ",".join(gained)
            elif rec.intent_mode == "PUSH_BLOCK":
                outcome = "pushed_block"
            elif rec.intent_mode == "BOMB_POINT":
                outcome = "bombed"
            else:
                outcome = "completed"
        else:
            outcome = trigger.value

        rec.outcome = outcome
        rec.loc_after = loc
        rec.elapsed_s = round(elapsed, 2)
        rec.dmg_delta = dmg_delta
        rec.hp_after = hp_now
        rec.items_gained = gained
        self.last_closed_record = rec

    def _emit_memory(self, op: str, summary: str, **data: Any) -> None:
        ev: dict[str, Any] = {
            "source": "hippocampus",
            "op": op,
            "summary": summary,
            "level": 0 if self.current_loc[0] == "overworld" else 1,
            "room": [int(self.current_loc[1]), int(self.current_loc[2])],
        }
        if data:
            ev["data"] = data
        self._pending_memory_events.append(ev)

    def drain_memory_events(self) -> list[dict[str, Any]]:
        if not self._pending_memory_events:
            return []
        out = list(self._pending_memory_events)
        self._pending_memory_events.clear()
        return out

    def _ensure_room(self, loc: LocationKey) -> RoomMemory:
        rm = self.rooms.get(loc)
        if rm is None:
            rm = RoomMemory(loc=loc)
            self.rooms[loc] = rm
        return rm

    # ------------------------------------------------------------------
    # Fair decoding of zobs_v1 tensors
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_player(link_hud: np.ndarray) -> dict[str, Any]:
        px = float(link_hud[0]) * 256.0
        py = float(link_hud[1]) * float(PLAYFIELD_HEIGHT) + float(PLAYFIELD_Y_OFFSET)
        vx = float(link_hud[2]) * 16.0
        vy = float(link_hud[3]) * 16.0
        fresh_room = bool(link_hud[4] > 0.5)
        facing_idx = int(np.argmax(link_hud[5:9])) if float(link_hud[5:9].sum()) > 0.5 else 1
        facing = DOOR_DIRS[facing_idx]
        hp_half = int(round(float(link_hud[15]) * 32.0))
        max_hp_half = max(2, int(round(float(link_hud[16]) * 32.0)))
        full_hp_beams = bool(link_hud[17] > 0.5)
        rupees = int(round(float(link_hud[18]) * 255.0))
        keys = int(round(float(link_hud[19]) * 16.0))
        bombs = int(round(float(link_hud[20]) * 16.0))
        b_idx = int(round(float(link_hud[21]) * 8.0))
        equipped_b = B_INDEX_TO_NAME.get(b_idx, "none")
        sword_tier = int(np.argmax(link_hud[22:26])) if float(link_hud[22:26].sum()) > 0.5 else 0
        magic_shield = bool(link_hud[26] > 0.5)
        ring_tier = int(np.argmax(link_hud[27:30])) if float(link_hud[27:30].sum()) > 0.5 else 0
        boomerang_tier = int(np.argmax(link_hud[30:33])) if float(link_hud[30:33].sum()) > 0.5 else 0
        has_bow_arrows = bool(link_hud[33] > 0.5)
        candle_tier = int(np.argmax(link_hud[34:37])) if float(link_hud[34:37].sum()) > 0.5 else 0
        has_ladder = bool(link_hud[37] > 0.5)
        room_elapsed_s = float(link_hud[38]) * 60.0
        return {
            "x": round(px, 1),
            "y": round(py, 1),
            "vx": round(vx, 2),
            "vy": round(vy, 2),
            "fresh_room": fresh_room,
            "facing": facing,
            "hp_half": hp_half,
            "max_hp_half": max_hp_half,
            "full_hp_beams": full_hp_beams,
            "rupees": rupees,
            "keys": keys,
            "bombs": bombs,
            "equipped_b": equipped_b,
            "sword_tier": sword_tier,
            "magic_shield": magic_shield,
            "ring_tier": ring_tier,
            "boomerang_tier": boomerang_tier,
            "has_bow_arrows": has_bow_arrows,
            "candle_tier": candle_tier,
            "has_ladder": has_ladder,
            "room_elapsed_s": round(room_elapsed_s, 2),
        }

    @staticmethod
    def _decode_enemies(enemies: np.ndarray, enemy_mask: np.ndarray) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(len(enemy_mask)):
            if not enemy_mask[i]:
                continue
            row = enemies[i]
            obj_id = int(round(float(row[0])))
            ex = float(row[10]) * 256.0
            ey = float(row[11]) * float(PLAYFIELD_HEIGHT) + float(PLAYFIELD_Y_OFFSET)
            dist = float(row[3]) * 256.0
            out.append({
                "id": obj_id,
                "x": round(ex, 1),
                "y": round(ey, 1),
                "dist": round(dist, 1),
                "flashing": bool(row[18] > 0.5),
                "spawning": bool(row[19] > 0.5),
                "carries_item": bool(row[20] > 0.5),
                "is_boss": obj_id in (ENEMY_AQUAMENTUS, ENEMY_DODONGO, ENEMY_DODONGO2, ENEMY_MANHANDLA),
                "is_wallmaster": obj_id == ENEMY_WALLMASTER,
            })
        return out

    @staticmethod
    def _decode_pickups(pickups: np.ndarray, pickup_mask: np.ndarray) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(len(pickup_mask)):
            if not pickup_mask[i]:
                continue
            row = pickups[i]
            sprite_id = int(round(float(row[0])))
            item_id = sprite_id - SPRITE_PICKUP_OFFSET
            name = ITEM_ID_NAMES.get(item_id, f"item_0x{item_id:02x}")
            px = float(row[10]) * 256.0
            py = float(row[11]) * float(PLAYFIELD_HEIGHT) + float(PLAYFIELD_Y_OFFSET)
            dist = float(row[3]) * 256.0
            price = int(round(float(row[12]) * 255.0))
            out.append({
                "sprite_id": sprite_id,
                "item_id": item_id,
                "name": name,
                "x": round(px, 1),
                "y": round(py, 1),
                "dist": round(dist, 1),
                "price": price,
            })
        return out

    @staticmethod
    def _decode_doors(
        exits: np.ndarray,
        grid: np.ndarray,
        *,
        is_overworld: bool,
        in_cave: bool,
        in_cellar: bool,
    ) -> dict[str, dict[str, Any]]:
        doors: dict[str, dict[str, Any]] = {}
        for idx, d in enumerate(DOOR_DIRS):
            present = bool(exits[idx, 0] > 0.5)
            is_open = bool(exits[idx, 1] > 0.5)
            is_locked = bool(exits[idx, 2] > 0.5)
            is_shutter = bool(exits[idx, 3] > 0.5)
            is_bombed = bool(exits[idx, 4] > 0.5)
            center_norm = float(exits[idx, 5])
            spans: list[tuple[int, int]] = []
            if present:
                if is_overworld and not in_cave:
                    spans = _extract_border_spans(grid, d)
                elif in_cave and d == "S":
                    spans = [(14, 17)]
                elif not in_cellar:
                    spans = [(15, 16)] if d in ("N", "S") else [(10, 11)]
            doors[d] = {
                "present": present,
                "open": is_open,
                "locked": is_locked,
                "shutter": is_shutter,
                "bombed": is_bombed,
                "center_norm": round(center_norm, 3),
                "spans": spans,
            }
        return doors

    def _infer_location(
        self,
        hud_map: np.ndarray,
        exits: np.ndarray,
        grid: np.ndarray,
        fresh_room: bool,
    ) -> LocationKey:
        is_ow = int(hud_map[0]) == 1
        col = int(hud_map[1])
        row = int(hud_map[2])

        if is_ow:
            layer = "overworld"
            # Detect Overworld cave fairly from exits + grid + transition invariant
            only_south_exit = (
                exits[0, 0] < 0.5
                and exits[2, 0] < 0.5
                and exits[3, 0] < 0.5
                and exits[1, 0] > 0.5
            )
            cave_door_inside = bool((grid[18:21, 14:18] == TILE_OPEN_DOOR).any())
            no_row21_open = not bool((grid[GRID_ROWS - 1, :] == TILE_OPEN_DOOR).any())
            prev_layer, prev_c, prev_r, prev_sub = self.current_loc
            if only_south_exit and (cave_door_inside or no_row21_open):
                sub = "cave"
            elif (
                self.initialized
                and prev_layer == "overworld"
                and (prev_c, prev_r) == (col, row)
            ):
                if fresh_room:
                    if prev_sub == "main" and only_south_exit:
                        sub = "cave"
                    else:
                        sub = "main"
                else:
                    sub = prev_sub
            else:
                sub = "main"
            return (layer, col, row, sub)

        # Dungeon layer (is_ow == 0)
        prev_layer, prev_c, prev_r, prev_sub = self.current_loc
        if self.initialized and prev_layer == "overworld":
            # Entering a dungeon from Overworld screen (prev_c, prev_r)
            layer = f"dungeon@0x{prev_r:x}{prev_c:x}"
            self.ledger.active_dungeon_layer = layer
            self.ledger.dungeon_entrance_ow.setdefault(layer, (prev_layer, prev_c, prev_r, "main"))
        elif self.initialized and prev_layer.startswith("dungeon@"):
            layer = prev_layer
        else:
            layer = self.ledger.active_dungeon_layer or "dungeon@start"
            self.ledger.active_dungeon_layer = layer

        in_cellar = float(exits[0:4, 0].sum()) < 0.5
        sub = "cellar" if in_cellar else "main"
        return (layer, col, row, sub)

    def _is_high_value_combat_drop(self, p: dict[str, Any], enemies_total: int) -> bool:
        """True if pickup ``p`` warrants preempting ``COMBAT`` to collect immediately."""
        if p.get("price", 0) > 0:
            return False
        name = p["name"]
        hp = int(self.player.get("hp_half", 6))
        max_hp = int(self.player.get("max_hp_half", 6))
        bombs = int(self.player.get("bombs", 0))
        if name == "clock":
            return enemies_total >= 2
        if name == "fairy":
            return hp < max_hp
        if name == "heart":
            # Preempt when injured (<= half HP or 1 heart away from full-HP sword beams)
            return hp <= max(2, max_hp // 2) or (hp == max_hp - 2 and int(self.player.get("sword_tier", 0)) > 0)
        if name == "bomb":
            return bombs < 4
        return False

    # ------------------------------------------------------------------
    # Main 15 Hz observation ingestion
    # ------------------------------------------------------------------

    def observe(self, obs: Mapping[str, np.ndarray]) -> WakeTrigger | None:
        """Ingest one fair ``zobs_v1`` observation and return a ``WakeTrigger`` if Cortex should wake."""
        self.decision_idx += 1
        self.clock_s = self.decision_idx / self.decisions_per_sec

        link_hud = np.asarray(obs["link_hud"], dtype=np.float32)
        hud_map = np.asarray(obs["hud_map"], dtype=np.int16)
        exits = np.asarray(obs["exits"], dtype=np.float32)
        grid = np.asarray(obs["grid"], dtype=np.uint8)
        enemies_arr = np.asarray(obs["enemies"], dtype=np.float32)
        enemy_mask = np.asarray(obs["enemy_mask"], dtype=np.bool_)
        pickups_arr = np.asarray(obs["pickups"], dtype=np.float32)
        pickup_mask = np.asarray(obs["pickup_mask"], dtype=np.bool_)
        weapons_arr = np.asarray(obs["weapons"], dtype=np.float32)
        weapon_mask = np.asarray(obs["weapon_mask"], dtype=np.bool_)

        self._last_grid = grid
        self.player = self._decode_player(link_hud)
        self.room_elapsed_s = float(self.player["room_elapsed_s"])
        if self.player["sword_tier"] > 0:
            self.ledger.has_sword_ever = True

        fresh_room = bool(self.player["fresh_room"])
        new_loc = self._infer_location(hud_map, exits, grid, fresh_room)
        prev_loc = self.current_loc

        self.has_map = bool(int(hud_map[5]) != 0)
        self.has_compass = bool(int(hud_map[6]) != 0)
        tri_c, tri_r = int(hud_map[3]), int(hud_map[4])
        if tri_c >= 0 and tri_r >= 0 and new_loc[0].startswith("dungeon@"):
            self.triforce_coord = (tri_c, tri_r)
            if self.ledger.triforce_rooms.get(new_loc[0]) != (tri_c, tri_r):
                self.ledger.triforce_rooms[new_loc[0]] = (tri_c, tri_r)
                tri_rm = self._ensure_room((new_loc[0], tri_c, tri_r, "main"))
                tri_rm.has_triforce_icon = True
                self._emit_memory(
                    "compass_triforce",
                    f"Compass marks Triforce at ({tri_c:x},{tri_r:x}) in {new_loc[0]}",
                    coord=[tri_c, tri_r],
                )
        elif new_loc[0] == "overworld":
            self.triforce_coord = None

        self.current_enemies = self._decode_enemies(enemies_arr, enemy_mask)
        self.current_pickups = self._decode_pickups(pickups_arr, pickup_mask)
        enemies_total = len(self.current_enemies)

        # Check live player bombs on screen
        bomb_live = False
        for i in range(len(weapon_mask)):
            if weapon_mask[i] and int(round(float(weapons_arr[i, 0]))) in (SPRITE_WPN_BOMB, SPRITE_WPN_BOMB_BLAST):
                bomb_live = True
                break
        self.bomb_live = bomb_live
        if bomb_live:
            self._bomb_seen_since_plan = True

        # Detect room/layer transition
        room_entered = False
        if not self.initialized:
            self.initialized = True
            self.current_loc = new_loc
            self.ledger.start_loc = new_loc
            if new_loc[0].startswith("dungeon@") and new_loc[3] == "main":
                self.ledger.dungeon_entrance_room.setdefault(new_loc[0], new_loc)
            rm = self._ensure_room(new_loc)
            rm.state = "current"
            rm.visit_count = 1
            self.last_room_entered = True
            self._refresh_current_room(rm, exits, grid, enemies_total)
            self._prev_hp_half = int(self.player["hp_half"])
            self._prev_enemies_total = enemies_total
            self._seen_enemies_this_visit = enemies_total > 0
            self._prev_pickup_sig = self._pickup_sig(self.current_pickups)
            self._record_milestone_event("episode_start")
            self._emit_memory("episode_start", f"Start at {new_loc}")
            return WakeTrigger.EPISODE_START

        if new_loc != prev_loc or fresh_room:
            room_entered = True
            self.last_room_entered = True
            old_rm = self._ensure_room(prev_loc)
            old_rm.state = "visited"

            # Record graph edge between prev_loc and new_loc
            self._link_transition(old_rm, prev_loc, new_loc)

            # Detect fair Triforce warp (dungeon non-entrance room -> Overworld at full HP)
            triforce_warped = False
            if prev_loc[0].startswith("dungeon@") and new_loc[0] == "overworld":
                entrance_rm = self.ledger.dungeon_entrance_room.get(prev_loc[0])
                left_via_entrance = (
                    entrance_rm is not None
                    and prev_loc == entrance_rm
                    and self.active_intent is not None
                    and self.active_intent.mode == IntentMode.EXIT_EDGE
                    and self.active_intent.direction == "S"
                )
                if not left_via_entrance and self.player["hp_half"] >= self.player["max_hp_half"]:
                    triforce_warped = True
                    self.ledger.triforce_warps += 1
                    self.ledger.cleared_dungeons.add(prev_loc[0])
                    self._record_milestone_event("triforce_warp")
                    self._emit_memory(
                        "triforce_cleared",
                        f"Triforce warp from {prev_loc} back to Overworld ({new_loc[1]:x},{new_loc[2]:x})",
                        dungeon=prev_loc[0],
                    )
                else:
                    self._record_milestone_event("exited_dungeon")
            elif prev_loc[0] == "overworld" and new_loc[0].startswith("dungeon@"):
                self._record_milestone_event("entered_dungeon")

            # Detect non-adjacent dungeon warp back to entrance (e.g., Wallmaster grab)
            warped_to_entrance = False
            if (
                prev_loc[0].startswith("dungeon@")
                and new_loc[0] == prev_loc[0]
                and prev_loc[3] == "main"
                and new_loc[3] == "main"
            ):
                entrance_rm = self.ledger.dungeon_entrance_room.get(prev_loc[0])
                manhattan = abs(new_loc[1] - prev_loc[1]) + abs(new_loc[2] - prev_loc[2])
                if entrance_rm is not None and new_loc == entrance_rm and manhattan > 1:
                    warped_to_entrance = True
                    old_rm.warped_to_entrance_count += 1
                    self._record_milestone_event("warped_to_entrance")
                    self._emit_memory(
                        "warped_to_entrance",
                        f"Warped from {prev_loc} back to dungeon entrance ({new_loc[1]:x},{new_loc[2]:x})",
                        from_loc=list(prev_loc),
                        count=old_rm.warped_to_entrance_count,
                    )

            self._collect_major_item_milestones()

            self.current_loc = new_loc
            if new_loc[0].startswith("dungeon@") and new_loc[3] == "main":
                self.ledger.dungeon_entrance_room.setdefault(new_loc[0], new_loc)

            rm = self._ensure_room(new_loc)
            rm.state = "current"
            rm.visit_count += 1
            self._seen_enemies_this_visit = enemies_total > 0
            self._threat_wakes_in_room = 0
            self._clear_settle_countdown = -1
            self._stalled_in_room.clear()
            self._alerted_hv_drops.clear()
            self._damage_since_cortex = 0
            self._refresh_current_room(rm, exits, grid, enemies_total)
            self._prev_hp_half = int(self.player["hp_half"])
            self._prev_enemies_total = enemies_total
            self._prev_pickup_sig = self._pickup_sig(self.current_pickups)
            self._close_last_decision(
                WakeTrigger.ROOM_ENTERED,
                triforce_warped=triforce_warped,
                warped_to_entrance=warped_to_entrance,
            )
            self._emit_memory(
                "room_enter",
                f"Entered {new_loc[0]} ({new_loc[1]:x},{new_loc[2]:x}:{new_loc[3]}) "
                f"enemies={enemies_total} pickups={len(self.current_pickups)}",
            )
            return WakeTrigger.ROOM_ENTERED

        # Same room: refresh fair room state & check triggers
        self.last_room_entered = False
        rm = self._ensure_room(self.current_loc)
        prev_shutters = self._prev_shutter_count
        prev_stairs_unreach = self._prev_stairs_unreachable
        prev_blocks = set(self._prev_block_set)
        self._refresh_current_room(rm, exits, grid, enemies_total)

        # HP delta & damage spike
        hp_now = int(self.player["hp_half"])
        if self._prev_hp_half is not None and hp_now < self._prev_hp_half:
            dmg_step = self._prev_hp_half - hp_now
            self._damage_since_cortex += dmg_step
            rm.dmg_taken_total += dmg_step
        self._prev_hp_half = hp_now

        # Enemy clear / appearance tracking
        if enemies_total > 0:
            self._seen_enemies_this_visit = True
            self._clear_settle_countdown = -1
        elif self._prev_enemies_total > 0 and enemies_total == 0:
            # Enemies just reached 0: start short settle window so delayed room drops & shutters appear
            self._clear_settle_countdown = self.clear_settle_decisions
            rm.cleared_all_enemies = True
            self._emit_memory(
                "room_clear",
                f"Cleared all enemies in {self.current_loc[0]} ({self.current_loc[1]:x},{self.current_loc[2]:x})",
            )
        elif not rm.saw_enemies and self.room_elapsed_s >= 0.45 and self.current_loc[3] == "main":
            # Confirmed empty room (no enemies spawned after 0.45s)
            rm.cleared_all_enemies = True

        # Trigger priority evaluation
        trigger: WakeTrigger | None = None

        # 1. Room clear settle finished (on Overworld, don't interrupt active EXIT_EDGE when Zora dives underwater!)
        ow_exiting = (
            self.current_loc[0] == "overworld"
            and self.active_intent is not None
            and self.active_intent.mode == IntentMode.EXIT_EDGE
        )
        if self._clear_settle_countdown > 0:
            self._clear_settle_countdown -= 1
            if self._clear_settle_countdown == 0:
                self._clear_settle_countdown = -1
                if not ow_exiting:
                    trigger = WakeTrigger.ROOM_CLEARED
        elif self._clear_settle_countdown == 0:
            self._clear_settle_countdown = -1
            if not ow_exiting:
                trigger = WakeTrigger.ROOM_CLEARED

        # 2. Mid-combat HIGH_VALUE_DROP preemption (Clock / Fairy / Heart / Bomb / Treasure)
        cur_pickup_sig = self._pickup_sig(self.current_pickups)
        new_pickups = cur_pickup_sig - self._prev_pickup_sig
        if trigger is None and enemies_total > 0 and self.active_intent is not None and self.active_intent.mode == IntentMode.COMBAT:
            for p in self.current_pickups:
                sig = (p["name"], int(p["x"]) // 16, int(p["y"]) // 16)
                if sig not in self._alerted_hv_drops and self._is_high_value_combat_drop(p, enemies_total):
                    self._alerted_hv_drops.add(sig)
                    self._emit_memory(
                        "high_value_drop",
                        f"Mid-combat {p['name']} at ({p['x']:.0f},{p['y']:.0f})",
                        item=p["name"],
                    )
                    trigger = WakeTrigger.HIGH_VALUE_DROP
                    break

        # 3. THREAT_APPEARED while executing non-COMBAT intent (cap to 1 per Overworld visit so Zora dive/resurface cannot loop!)
        if trigger is None and enemies_total > 0 and self._prev_enemies_total == 0:
            if self.active_intent is not None and self.active_intent.mode != IntentMode.COMBAT:
                allow_threat = (self.current_loc[0] != "overworld") or (self._threat_wakes_in_room == 0)
                if allow_threat:
                    self._threat_wakes_in_room += 1
                    trigger = WakeTrigger.THREAT_APPEARED

        # 4. PICKUP_APPEARED while room has 0 enemies (e.g. cave Sword finished scrolling, or delayed Key!)
        if trigger is None and enemies_total == 0 and new_pickups:
            # Ignore if we're already heading to a pickup at the same location
            already_targeting = False
            if self.active_intent is not None and self.active_intent.mode == IntentMode.GOTO_POINT:
                for p in self.current_pickups:
                    if math.hypot(p["x"] - self.active_intent.tx, p["y"] - self.active_intent.ty) <= 16.0:
                        already_targeting = True
                        break
            if not already_targeting:
                self._emit_memory(
                    "pickup_appeared",
                    f"Pickup appeared: {[p['name'] for p in self.current_pickups]}",
                )
                trigger = WakeTrigger.PICKUP_APPEARED

        # 5. INTENT_COMPLETED
        if trigger is None and self.active_intent is not None:
            if self._check_intent_completed(
                self.active_intent,
                prev_shutters=prev_shutters,
                prev_stairs_unreach=prev_stairs_unreach,
                prev_blocks=prev_blocks,
            ):
                trigger = WakeTrigger.INTENT_COMPLETED

        # 6. DAMAGE_SPIKE
        if trigger is None and self._damage_since_cortex >= self.damage_spike_half_hearts:
            # Don't spam DAMAGE_SPIKE during COMBAT unless HP is critical or non-combat
            if self.active_intent is None or self.active_intent.mode != IntentMode.COMBAT or hp_now <= 4:
                self._damage_since_cortex = 0
                trigger = WakeTrigger.DAMAGE_SPIKE

        # 7. STALLED
        if trigger is None and self.active_intent is not None:
            if self._check_stalled(self.active_intent, enemies_total):
                self._stalled_in_room.append(self._intent_tag(self.active_intent))
                rm.stalls_total += 1
                self._emit_memory(
                    "stall",
                    f"Stalled on {self._intent_tag(self.active_intent)}",
                )
                trigger = WakeTrigger.STALLED

        self._prev_enemies_total = enemies_total
        self._prev_pickup_sig = cur_pickup_sig
        if trigger is not None:
            self._collect_major_item_milestones()
            self._close_last_decision(trigger)
        return trigger

    def _pickup_sig(self, pickups: list[dict[str, Any]]) -> set[tuple[str, int, int]]:
        return {(p["name"], int(p["x"]) // 16, int(p["y"]) // 16) for p in pickups}

    def _refresh_current_room(
        self,
        rm: RoomMemory,
        exits: np.ndarray,
        grid: np.ndarray,
        enemies_total: int,
    ) -> None:
        is_ow = self.current_loc[0] == "overworld"
        in_cave = self.current_loc[3] == "cave"
        in_cellar = self.current_loc[3] == "cellar"

        doors = self._decode_doors(exits, grid, is_overworld=is_ow, in_cave=in_cave, in_cellar=in_cellar)
        reach_mask: np.ndarray | None = None
        if not in_cave and not in_cellar:
            reach_mask = _reachable_tile_mask(
                grid,
                float(self.player["x"]),
                float(self.player["y"]),
                bool(self.player["has_ladder"]),
            )
            # Fair reachability filter on Overworld screens divided by rivers/lakes/cliffs
            if is_ow and int(reach_mask.sum()) >= 4:
                for d, info in doors.items():
                    if info["present"] and info["open"] and info["spans"]:
                        ok_spans = [sp for sp in info["spans"] if _span_is_reachable(reach_mask, d, sp)]
                        if ok_spans:
                            info["spans"] = ok_spans
                        else:
                            info["open"] = False
                            info["unreachable"] = True
                            info["spans"] = []
        self.current_doors = doors
        rm.doors = doors
        rm.has_shutter = any(info["present"] and info["shutter"] for info in doors.values())
        rm.has_locked_door = any(info["present"] and info["locked"] for info in doors.values())

        # Discover adjacent "seen" rooms for open/locked/shutter doors in main rooms
        if not in_cave and not in_cellar:
            layer, col, row, _ = self.current_loc
            for d, info in doors.items():
                if not info["present"]:
                    continue
                dc, dr = DIR_DELTA[d]
                nc, nr = col + dc, row + dr
                if 0 <= nc <= 15 and 0 <= nr <= 7:
                    nb_loc: LocationKey = (layer, nc, nr, "main")
                    self._ensure_room(nb_loc)
                    rm.links.setdefault(d, nb_loc)
                    # Record reverse link only for dungeon symmetric doors (overworld splits can be one-way)
                    if not is_ow:
                        nb_rm = self.rooms[nb_loc]
                        nb_rm.links.setdefault(OPPOSITE_DIR[d], self.current_loc)

        # Cave mouth / dungeon entrance / interior stairs
        if not in_cave and not in_cellar:
            cave_xy = _detect_cave_xy(grid)
            if cave_xy is not None:
                rm.cave_xy = cave_xy
            rm.stairs_unreachable = _are_stairs_unreachable(
                grid,
                float(self.player["x"]),
                float(self.player["y"]),
                bool(self.player["has_ladder"]),
                reach_mask=reach_mask,
            )
        else:
            rm.stairs_unreachable = False

        # Pure-geometry topological landmarks from fair 22x32 grid
        rm.landmarks = extract_geometry_landmarks(
            grid,
            doors,
            rm.cave_xy,
            is_overworld=is_ow,
            in_cave=in_cave,
            in_cellar=in_cellar,
        )

        # Interior 2x2 push-block candidates (dungeons only)
        if not is_ow and not in_cellar:
            self.current_blocks = _detect_interior_blocks(grid)
            rm.blocks = list(self.current_blocks)
        else:
            self.current_blocks = []

        if enemies_total > 0:
            rm.saw_enemies = True
            # Note: don't unset cleared_all_enemies if enemies respawned on a later visit? Actually
            # in Zelda 1, enemies CAN respawn on revisit, so track cleared for THIS visit accurately.
            if self.room_elapsed_s < 0.5 and rm.visit_count > 1:
                rm.cleared_all_enemies = False

        rm.pickups_seen = list(self.current_pickups)
        # Record fair observed contents of an Overworld cave on its parent main screen
        if is_ow and in_cave:
            parent_loc: LocationKey = (self.current_loc[0], self.current_loc[1], self.current_loc[2], "main")
            parent_rm = self._ensure_room(parent_loc)
            parent_rm.cave_visited = True
            if self.current_pickups:
                entries = [
                    f"{p['name']}:{int(p['price'])}r" if int(p.get("price", 0) or 0) > 0 else str(p["name"])
                    for p in self.current_pickups
                ]
                merged = tuple(dict.fromkeys((*parent_rm.cave_contents, *entries)))
                parent_rm.cave_contents = merged
                if parent_rm.cave_kind != "dungeon":
                    has_priced = any(int(p.get("price", 0) or 0) > 0 for p in self.current_pickups)
                    parent_rm.cave_kind = "shop" if has_priced else "item_cave"
            elif parent_rm.cave_kind in ("unknown", "cave") and not parent_rm.cave_contents:
                parent_rm.cave_kind = "empty_cave"
        self._prev_shutter_count = sum(1 for info in doors.values() if info["present"] and info["shutter"])
        self._prev_stairs_unreachable = rm.stairs_unreachable
        self._prev_block_set = {(r0, c0) for r0, c0, _, _ in self.current_blocks}

    def _link_transition(self, old_rm: RoomMemory, prev_loc: LocationKey, new_loc: LocationKey) -> None:
        p_layer, pc, pr, p_sub = prev_loc
        n_layer, nc, nr, n_sub = new_loc
        if p_layer == n_layer and p_sub == "main" and n_sub == "main":
            dc, dr = nc - pc, nr - pr
            for d, (ddc, ddr) in DIR_DELTA.items():
                if (dc, dr) == (ddc, ddr):
                    old_rm.links[d] = new_loc
                    if self.active_intent is not None and self.active_intent.span is not None:
                        old_rm.span_links[(d, self.active_intent.span[0], self.active_intent.span[1])] = new_loc
                    new_rm = self._ensure_room(new_loc)
                    new_rm.links.setdefault(OPPOSITE_DIR[d], prev_loc)
                    break
        elif p_sub == "main" and n_sub in ("cave", "cellar"):
            old_rm.cave_visited = True
            old_rm.cave_target = new_loc
            old_rm.cave_kind = n_sub
        elif p_layer == "overworld" and n_layer.startswith("dungeon@"):
            old_rm.cave_visited = True
            old_rm.cave_target = new_loc
            old_rm.cave_kind = "dungeon"

    def _check_intent_completed(
        self,
        intent: Intent,
        *,
        prev_shutters: int,
        prev_stairs_unreach: bool,
        prev_blocks: set[tuple[int, int]],
    ) -> bool:
        px = float(self.player["x"])
        py = float(self.player["y"])
        if intent.mode == IntentMode.GOTO_POINT:
            dist = math.hypot(intent.tx - px, intent.ty - py)
            # Track whether a pickup was at the target when we started, and wake once it is collected!
            has_pickup_near_target = any(
                math.hypot(p["x"] - intent.tx, p["y"] - intent.ty) <= 18.0
                for p in self.current_pickups
            )
            if has_pickup_near_target:
                self._target_pickup_seen_since_plan = True
                # Keep walking onto the pickup until it is actually collected (or stalls)
                return False
            elif self._target_pickup_seen_since_plan:
                return True
            # If targeting a cave/dungeon mouth or interior stairs, wait for ROOM_ENTERED (or stall)
            rm = self._ensure_room(self.current_loc)
            if rm.cave_xy is not None and math.hypot(rm.cave_xy[0] - intent.tx, rm.cave_xy[1] - intent.ty) <= 16.0:
                return False
            # Inside a cave with no pickup yet, don't complete early while waiting for text to finish
            if self.current_loc[3] == "cave" and not self.current_pickups and self.room_elapsed_s < 1.5:
                return False
            if dist <= self.arrival_radius:
                return True
        elif intent.mode == IntentMode.BOMB_POINT:
            if self._bomb_seen_since_plan and not self.bomb_live:
                return True
        elif intent.mode == IntentMode.PUSH_BLOCK:
            cur_shutters = sum(1 for info in self.current_doors.values() if info["present"] and info["shutter"])
            cur_blocks = {(r0, c0) for r0, c0, _, _ in self.current_blocks}
            rm = self._ensure_room(self.current_loc)
            if cur_shutters < prev_shutters or (prev_stairs_unreach and not rm.stairs_unreachable):
                return True
            if prev_blocks and cur_blocks != prev_blocks:
                return True
        return False

    def _check_stalled(self, intent: Intent, enemies_total: int) -> bool:
        px = float(self.player["x"])
        py = float(self.player["y"])
        elapsed = self.decision_idx - self._intent_start_decision
        if intent.mode == IntentMode.COMBAT:
            if self._clear_settle_countdown >= 0:
                return False
            if enemies_total == 0 and elapsed >= max(8, self.clear_settle_decisions + 2):
                return True
            return elapsed >= self.combat_stall_decisions

        # Track best Euclidean distance to target for GOTO / EXIT / BOMB / PUSH
        dist = math.hypot(intent.tx - px, intent.ty - py)
        if dist + 6.0 < self._best_dist:
            self._best_dist = dist
            self._last_progress_decision = self.decision_idx

        limit = self.stall_decisions
        if intent.mode == IntentMode.PUSH_BLOCK:
            limit = max(30, int(round(3.5 * self.decisions_per_sec)))
        elif self.current_loc[3] == "cave" and self.room_elapsed_s < 2.2:
            # Allow Old Man text scroll to finish before calling stall inside a cave
            return False

        return (self.decision_idx - self._last_progress_decision) >= limit

    @staticmethod
    def _intent_tag(intent: Intent) -> str:
        if intent.mode == IntentMode.EXIT_EDGE:
            sp = f":{intent.span[0]}-{intent.span[1]}" if intent.span else ""
            return f"EXIT:{intent.direction}{sp}"
        if intent.mode == IntentMode.PUSH_BLOCK:
            return f"PUSH:{int(intent.tx)},{int(intent.ty)}:{intent.direction}"
        return f"{intent.mode.name}:{int(intent.tx)},{int(intent.ty)}"

    def record_plan(
        self,
        intent: Intent,
        trigger: WakeTrigger,
        notes: str = "",
        *,
        objective: str = "",
        allow_objective_update: bool = False,
        preserve_milestones: bool = False,
        label: str = "",
    ) -> None:
        """Record a Cortex decision and reset per-intent progress trackers."""
        same_room_same_intent = (
            self.active_intent is not None
            and not self.last_room_entered
            and trigger not in (WakeTrigger.EPISODE_START, WakeTrigger.ROOM_ENTERED, WakeTrigger.STALLED)
            and self._intent_tag(intent) == self._intent_tag(self.active_intent)
        )
        self.active_intent = intent
        if not same_room_same_intent:
            self._intent_start_decision = self.decision_idx
            self._last_progress_decision = self.decision_idx
            px = float(self.player.get("x", 128.0))
            py = float(self.player.get("y", 148.0))
            self._best_dist = math.hypot(intent.tx - px, intent.ty - py)
        self._plan_clock_s = self.clock_s
        self._plan_hp_half = int(self.player.get("hp_half", 6))
        self._plan_inv = self._current_inv_state()
        if preserve_milestones and self._pending_milestone_events and not self._milestone_carryover_used:
            self._milestone_carryover_used = True
        else:
            self._pending_milestone_events.clear()
            self._milestone_carryover_used = False
        self._bomb_seen_since_plan = False
        self._target_pickup_seen_since_plan = any(
            math.hypot(p["x"] - intent.tx, p["y"] - intent.ty) <= 18.0
            for p in self.current_pickups
        )
        self._damage_since_cortex = 0

        if intent.mode == IntentMode.PUSH_BLOCK and intent.direction:
            rm = self._ensure_room(self.current_loc)
            # Mark closest 2x2 block + direction as tried
            if rm.blocks:
                best = min(rm.blocks, key=lambda b: math.hypot(b[2] - intent.tx, b[3] - intent.ty))
                rm.pushed_blocks.add((best[0], best[1], intent.direction))

        if objective and (allow_objective_update or not self.objective):
            trimmed_obj = " ".join(str(objective).strip().split())
            if len(trimmed_obj) > self.max_objective_chars:
                trimmed_obj = trimmed_obj[: self.max_objective_chars]
            self.objective = trimmed_obj

        if notes:
            trimmed = str(notes).strip()
            if len(trimmed) > self.max_notes_chars:
                trimmed = trimmed[: self.max_notes_chars]
            self.notes = trimmed

        self.recent_history.append(
            DecisionRecord(
                decision_idx=self.decision_idx,
                clock_s=self.clock_s,
                loc=self.current_loc,
                trigger=trigger.value,
                intent_mode=intent.mode.name,
                target_xy=(float(intent.tx), float(intent.ty)),
                direction=intent.direction,
                label=label,
                notes=notes[:120] if notes else "",
            )
        )

    def snapshot(self, *, screen_rgb: np.ndarray | None = None) -> HippocampusSnapshot:
        """Build an immutable strictly-fair snapshot for ``Cortex.plan()``."""
        rm = self._ensure_room(self.current_loc)
        px = float(self.player.get("x", 128.0))
        py = float(self.player.get("y", 148.0))
        grid_tuple = (
            tuple(tuple(int(v) for v in row) for row in self._last_grid)
            if self._last_grid is not None
            else ()
        )
        return HippocampusSnapshot(
            decision_idx=self.decision_idx,
            clock_s=self.clock_s,
            room_elapsed_s=self.room_elapsed_s,
            current_loc=self.current_loc,
            is_overworld=(self.current_loc[0] == "overworld"),
            in_cave=(self.current_loc[3] == "cave"),
            in_cellar=(self.current_loc[3] == "cellar"),
            has_map=self.has_map,
            has_compass=self.has_compass,
            triforce_coord=self.triforce_coord,
            player=dict(self.player),
            current_enemies=tuple(dict(e) for e in self.current_enemies),
            current_enemies_total=len(self.current_enemies),
            current_pickups=tuple(dict(p) for p in self.current_pickups),
            current_doors={d: dict(v) for d, v in self.current_doors.items()},
            current_blocks=tuple(self.current_blocks),
            current_room_mem=rm,
            rooms=dict(self.rooms),
            ledger=self.ledger,
            active_intent=self.active_intent,
            recent_history=tuple(self.recent_history),
            notes=self.notes,
            stalled_in_room=tuple(self._stalled_in_room),
            room_ascii=render_room_ascii(self._last_grid, (px, py), self.current_enemies, self.current_pickups),
            world_ascii=render_world_ascii(self.rooms, self.current_loc),
            world_ascii_compact=render_world_ascii_compact(self.rooms, self.current_loc),
            room_grid=grid_tuple,
            macro_summary=build_macro_summary(self.rooms, self.current_loc, self.ledger),
            milestone_events=tuple(self._pending_milestone_events),
            objective=self.objective,
            screen_rgb=screen_rgb,
        )
