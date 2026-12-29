"""Fair 22x32 playfield grid, visible exits, and Dijkstra geodesic goal_grid (zobs_v1).

FAIRNESS INVARIANT (zelda1_brainstorm_and_harness.md §3.3):
- Intact uncracked bombable dungeon walls read identically to solid walls (TILE_WALL, exit present=0).
- Unrevealed overworld bomb secrets read identically to solid walls (TILE_WALL).
- Opened bomb holes ARE visibly holes on screen and read as TILE_OPEN_DOOR (exit is_bombed_hole=1).
- Pending push blocks look identical to regular interior blocks (TILE_BLOCK) until pushed.
"""
from __future__ import annotations

from collections import deque
import heapq

import numpy as np

from .constants import (
    ADDR_CUR_OPENED_DOORS,
    ADDR_FIRST_UNWALKABLE,
    ADDR_LEVEL,
    ADDR_MODE,
    ADDR_ROOM_ID,
    EXIT_FEATURES,
    EXIT_SLOTS,
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    MODE_CAVE,
    MODE_CELLAR,
    MODE_SHORTCUT_CAVE,
    PRG_ATTR_OFFSETS,
    PRG_WORLD_FLAGS_PTR,
    TILE_BLOCK,
    TILE_CLOSED_DOOR,
    TILE_LAYOUT_OFFSET,
    TILE_OPEN_DOOR,
    TILE_STAIRS_CAVE,
    TILE_STATUE_ROCK,
    TILE_WALKABLE,
    TILE_WALL,
    TILE_WATER,
)
from .intent import Intent, IntentMode

# Verified against triforce/crates/zelda/src/room.rs and tiles.rs
OW_FIRST_UNWALKABLE = 0x89
UW_FIRST_UNWALKABLE = 0x74
OW_WALKABLE_OVERRIDES = frozenset({0x8D, 0x8E, 0x8F, 0x91, 0x92, 0x93, 0xD5})
TOP_CAVE_TILE = 0xF3
BOTTOM_CAVE_TILE = 0x24

# Door corridor cells: (row_start, row_end, col_start, col_end)
DOOR_CELLS = {
    "N": (0, 4, 15, 17),
    "S": (18, 22, 15, 17),
    "W": (10, 12, 0, 4),
    "E": (10, 12, 28, 32),
}

# DoorType enum bits from asm:Door_LayOut
DOOR_TYPE_OPEN = 0
DOOR_TYPE_WALL = 1
DOOR_TYPE_FALSE_WALL = 2
DOOR_TYPE_FALSE_WALL2 = 3
DOOR_TYPE_BOMB = 4
DOOR_TYPE_KEY = 5
DOOR_TYPE_KEY2 = 6
DOOR_TYPE_SHUTTER = 7

# Precomputed LUT cache keyed by (overworld: bool, threshold: int)
_LUT_CACHE: dict[tuple[bool, int], np.ndarray] = {}


def _get_tile_lut(overworld: bool, threshold: int) -> np.ndarray:
    key = (overworld, threshold)
    lut = _LUT_CACHE.get(key)
    if lut is not None:
        return lut
    lut = np.full(256, TILE_WALL, dtype=np.uint8)
    for t in range(256):
        if 0x70 <= t <= 0x73:
            lut[t] = TILE_STAIRS_CAVE
        elif t < threshold or (overworld and t in OW_WALKABLE_OVERRIDES):
            lut[t] = TILE_WALKABLE
        elif (overworld and 0x8D <= t < 0x99) or (not overworld and t == 0xF4):
            lut[t] = TILE_WATER
        elif not overworld and 0xB0 <= t <= 0xB3:
            lut[t] = TILE_BLOCK
        elif overworld and 0xBC <= t <= 0xC3:
            lut[t] = TILE_STATUE_ROCK
        elif overworld and t == TOP_CAVE_TILE:
            lut[t] = TILE_STAIRS_CAVE
    _LUT_CACHE[key] = lut
    return lut


def _room_flags(ram: np.ndarray, room_id: int) -> int:
    lo = int(ram[PRG_WORLD_FLAGS_PTR])
    hi = int(ram[PRG_WORLD_FLAGS_PTR + 1])
    addr = lo | (hi << 8)
    if 0 < addr < 0x800:
        idx = addr + (room_id & 0x7F)
        if idx < 0x800:
            return int(ram[idx])
    return 0


def raw_tiles_22x32(ram: np.ndarray) -> np.ndarray:
    """Return raw NES PlayAreaTiles as shape ``(22, 32)`` uint8 ``[row, col]``."""
    raw = ram[TILE_LAYOUT_OFFSET : TILE_LAYOUT_OFFSET + GRID_COLS * GRID_ROWS]
    # Stored column-major [32][22] in PRG-RAM $6530
    return raw.reshape(GRID_COLS, GRID_ROWS).T


def extract_fair_grid_and_exits(ram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly visual ``grid`` ``(22, 32) uint8`` and ``exits`` ``(5, 6) float32``.

    Intact bombable dungeon walls & unrevealed overworld bomb secrets are NEVER disclosed:
    they map to ``TILE_WALL`` and ``present = 0.0``.
    """
    level = int(ram[ADDR_LEVEL])
    mode = int(ram[ADDR_MODE])
    room_id = int(ram[ADDR_ROOM_ID]) & 0x7F
    overworld = level == 0
    in_cave = mode in (MODE_CAVE, MODE_SHORTCUT_CAVE)
    in_cellar = mode == MODE_CELLAR

    threshold = int(ram[ADDR_FIRST_UNWALKABLE])
    if threshold == 0:
        threshold = OW_FIRST_UNWALKABLE if overworld else UW_FIRST_UNWALKABLE

    tiles = raw_tiles_22x32(ram)
    lut = _get_tile_lut(overworld, threshold)
    grid = lut[tiles].copy()

    # Overworld cave mouth bottom half ($24 directly beneath $F3)
    if overworld and not in_cave:
        cave_bottom = (tiles[:-1, :] == TOP_CAVE_TILE) & (tiles[1:, :] == BOTTOM_CAVE_TILE)
        grid[1:, :][cave_bottom] = TILE_STAIRS_CAVE

    exits = np.zeros((EXIT_SLOTS, EXIT_FEATURES), dtype=np.float32)

    if not overworld and not in_cellar and not in_cave:
        # Dungeon room: decode 4 cardinal doors fairly
        attr_a = int(ram[PRG_ATTR_OFFSETS[0] + room_id])
        attr_b = int(ram[PRG_ATTR_OFFSETS[1] + room_id])
        flags = _room_flags(ram, room_id)
        cur_opened = int(ram[ADDR_CUR_OPENED_DOORS])

        door_specs = (
            (0, "N", (attr_a >> 5) & 7, 8, 0.5),
            (1, "S", (attr_a >> 2) & 7, 4, 0.5),
            (2, "W", (attr_b >> 5) & 7, 2, 0.5),
            (3, "E", (attr_b >> 2) & 7, 1, 0.5),
        )
        for slot_idx, dname, dtype, dir_bit, center_norm in door_specs:
            r0, r1, c0, c1 = DOOR_CELLS[dname]
            if dtype in (DOOR_TYPE_WALL, DOOR_TYPE_FALSE_WALL, DOOR_TYPE_FALSE_WALL2):
                # Solid wall (never an exit)
                continue

            is_open = (dtype == DOOR_TYPE_OPEN) or bool(flags & dir_bit) or bool(cur_opened & dir_bit)
            if dtype == DOOR_TYPE_BOMB and not is_open:
                # FAIRNESS INVARIANT: intact uncracked bombable wall looks 100% identical to a solid wall!
                continue

            # Visible door or blown-open bomb hole
            exits[slot_idx, 0] = 1.0  # present
            exits[slot_idx, 1] = 1.0 if is_open else 0.0
            exits[slot_idx, 2] = 1.0 if (not is_open and dtype in (DOOR_TYPE_KEY, DOOR_TYPE_KEY2)) else 0.0
            exits[slot_idx, 3] = 1.0 if (not is_open and dtype == DOOR_TYPE_SHUTTER) else 0.0
            exits[slot_idx, 4] = 1.0 if (is_open and dtype == DOOR_TYPE_BOMB) else 0.0
            exits[slot_idx, 5] = center_norm
            grid[r0:r1, c0:c1] = TILE_OPEN_DOOR if is_open else TILE_CLOSED_DOOR

    elif overworld and not in_cave:
        # Overworld edges: mark walkable border cells as open edge & populate exits[0..4]
        # N edge (row 0), S edge (row 21), W edge (col 0), E edge (col 31)
        n_cols = np.flatnonzero(grid[0, :] == TILE_WALKABLE)
        if n_cols.size > 0:
            grid[0, n_cols] = TILE_OPEN_DOOR
            exits[0, 0] = 1.0
            exits[0, 1] = 1.0
            exits[0, 5] = float(n_cols.mean()) / float(GRID_COLS - 1)

        s_cols = np.flatnonzero(grid[GRID_ROWS - 1, :] == TILE_WALKABLE)
        if s_cols.size > 0:
            grid[GRID_ROWS - 1, s_cols] = TILE_OPEN_DOOR
            exits[1, 0] = 1.0
            exits[1, 1] = 1.0
            exits[1, 5] = float(s_cols.mean()) / float(GRID_COLS - 1)

        w_rows = np.flatnonzero(grid[:, 0] == TILE_WALKABLE)
        if w_rows.size > 0:
            grid[w_rows, 0] = TILE_OPEN_DOOR
            exits[2, 0] = 1.0
            exits[2, 1] = 1.0
            exits[2, 5] = float(w_rows.mean()) / float(GRID_ROWS - 1)

        e_rows = np.flatnonzero(grid[:, GRID_COLS - 1] == TILE_WALKABLE)
        if e_rows.size > 0:
            grid[e_rows, GRID_COLS - 1] = TILE_OPEN_DOOR
            exits[3, 0] = 1.0
            exits[3, 1] = 1.0
            exits[3, 5] = float(e_rows.mean()) / float(GRID_ROWS - 1)

    elif in_cave:
        # Cave exit is always South center doorway
        exits[1, 0] = 1.0
        exits[1, 1] = 1.0
        exits[1, 5] = 0.5
        grid[18:22, 14:18] = np.where(
            grid[18:22, 14:18] == TILE_WALKABLE, TILE_OPEN_DOOR, grid[18:22, 14:18]
        )

    # Slot 4: visible interior stairs / cave mouth
    stairs_rc = np.argwhere(grid == TILE_STAIRS_CAVE)
    if stairs_rc.size > 0:
        exits[4, 0] = 1.0
        exits[4, 1] = 1.0
        # Normalized horizontal center of the stair/cave feature
        exits[4, 5] = float(stairs_rc[:, 1].mean()) / float(GRID_COLS - 1)

    return grid, exits


def compute_goal_grid(
    grid: np.ndarray,
    intent: Intent,
    has_ladder: bool = False,
    has_key: bool = False,
    decay: float = 12.0,
) -> np.ndarray:
    """Compute fair Dijkstra geodesic field ``exp(-d / decay)`` over ``grid`` ``(22, 32)``.

    Returns an all-zero grid when ``intent.mode == IntentMode.COMBAT``.
    """
    if intent.mode == IntentMode.COMBAT:
        return np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

    # Determine seed cells at distance 0
    seeds: list[tuple[int, int]] = []
    if intent.mode == IntentMode.EXIT_EDGE and intent.direction is not None:
        d = intent.direction
        lo, hi = intent.span if intent.span is not None else (0, 31)
        if d == "N":
            for c in range(max(0, lo), min(GRID_COLS - 1, hi) + 1):
                if grid[0, c] in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (
                    has_key and grid[0, c] == TILE_CLOSED_DOOR
                ):
                    seeds.append((0, c))
            if not seeds:
                seeds = [(0, 15), (0, 16)]
        elif d == "S":
            for c in range(max(0, lo), min(GRID_COLS - 1, hi) + 1):
                if grid[GRID_ROWS - 1, c] in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (
                    has_key and grid[GRID_ROWS - 1, c] == TILE_CLOSED_DOOR
                ):
                    seeds.append((GRID_ROWS - 1, c))
            if not seeds:
                seeds = [(GRID_ROWS - 1, 15), (GRID_ROWS - 1, 16)]
        elif d == "W":
            for r in range(max(0, lo), min(GRID_ROWS - 1, hi) + 1):
                if grid[r, 0] in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (
                    has_key and grid[r, 0] == TILE_CLOSED_DOOR
                ):
                    seeds.append((r, 0))
            if not seeds:
                seeds = [(10, 0), (11, 0)]
        elif d == "E":
            for r in range(max(0, lo), min(GRID_ROWS - 1, hi) + 1):
                if grid[r, GRID_COLS - 1] in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (
                    has_key and grid[r, GRID_COLS - 1] == TILE_CLOSED_DOOR
                ):
                    seeds.append((r, GRID_COLS - 1))
            if not seeds:
                seeds = [(10, GRID_COLS - 1), (11, GRID_COLS - 1)]
    elif intent.mode == IntentMode.PUSH_BLOCK and intent.direction in ("N", "S", "W", "E"):
        col = int(max(0, min(GRID_COLS - 1, int(intent.tx) // 8)))
        row = int(max(0, min(GRID_ROWS - 1, (int(intent.ty) - GAMEPLAY_START_Y) // 8)))
        # Locate the 2x2 block metatile containing (row, col) (or nearest adjacent TILE_BLOCK)
        block_cells: list[tuple[int, int]] = []
        anchor: tuple[int, int] | None = None
        if grid[row, col] == TILE_BLOCK:
            anchor = (row, col)
        else:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and grid[nr, nc] == TILE_BLOCK:
                        anchor = (nr, nc)
                        break
                if anchor is not None:
                    break
        if anchor is not None:
            r0 = anchor[0] & ~1
            c0 = anchor[1] & ~1
            for rr in range(r0, min(GRID_ROWS, r0 + 2)):
                for cc in range(c0, min(GRID_COLS, c0 + 2)):
                    if grid[rr, cc] == TILE_BLOCK:
                        block_cells.append((rr, cc))
        if not block_cells:
            block_cells = [(row, col)]
        r_min = min(r for r, _ in block_cells)
        r_max = max(r for r, _ in block_cells)
        c_min = min(c for _, c in block_cells)
        c_max = max(c for _, c in block_cells)

        # Seed walkable tiles immediately on the OPPOSITE face so Link walks around to push in `direction`
        d = intent.direction
        if d == "N":
            cand = [(r_max + 1, c) for c in range(c_min, c_max + 1)]
        elif d == "S":
            cand = [(r_min - 1, c) for c in range(c_min, c_max + 1)]
        elif d == "W":
            cand = [(r, c_max + 1) for r in range(r_min, r_max + 1)]
        else:  # "E"
            cand = [(r, c_min - 1) for r in range(r_min, r_max + 1)]

        for ar, ac in cand:
            if 0 <= ar < GRID_ROWS and 0 <= ac < GRID_COLS:
                t = int(grid[ar, ac])
                if t in (TILE_WALKABLE, TILE_OPEN_DOOR, TILE_STAIRS_CAVE) or (has_ladder and t == TILE_WATER):
                    seeds.append((ar, ac))
        if not seeds:
            seeds.append((row, col))
    else:
        col = int(max(0, min(GRID_COLS - 1, int(intent.tx) // 8)))
        row = int(max(0, min(GRID_ROWS - 1, (int(intent.ty) - GAMEPLAY_START_Y) // 8)))
        seeds.append((row, col))

    # Build traversal cost table strictly from fair `grid`
    # Passable tiles cost 1.0; water costs 2.0 with ladder else impassable; locked doors passable if has_key.
    passable = (
        (grid == TILE_WALKABLE)
        | (grid == TILE_OPEN_DOOR)
        | (grid == TILE_STAIRS_CAVE)
    )
    if has_key:
        passable = passable | (grid == TILE_CLOSED_DOOR)

    if not has_ladder:
        # Unweighted BFS is fastest when all passable edges have unit cost
        dist = np.full((GRID_ROWS, GRID_COLS), -1, dtype=np.int32)
        q: deque[tuple[int, int]] = deque()
        for r, c in seeds:
            if dist[r, c] == -1:
                dist[r, c] = 0
                q.append((r, c))
        while q:
            r, c = q.popleft()
            nd = dist[r, c] + 1
            if r > 0 and dist[r - 1, c] == -1 and passable[r - 1, c]:
                dist[r - 1, c] = nd
                q.append((r - 1, c))
            if r + 1 < GRID_ROWS and dist[r + 1, c] == -1 and passable[r + 1, c]:
                dist[r + 1, c] = nd
                q.append((r + 1, c))
            if c > 0 and dist[r, c - 1] == -1 and passable[r, c - 1]:
                dist[r, c - 1] = nd
                q.append((r, c - 1))
            if c + 1 < GRID_COLS and dist[r, c + 1] == -1 and passable[r, c + 1]:
                dist[r, c + 1] = nd
                q.append((r, c + 1))
        out = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        reached = dist >= 0
        out[reached] = np.exp(-dist[reached].astype(np.float32) / np.float32(decay))
        return out

    # Weighted Dijkstra when ladder allows crossing water
    dist_f = np.full((GRID_ROWS, GRID_COLS), np.inf, dtype=np.float32)
    heap: list[tuple[float, int, int]] = []
    for r, c in seeds:
        dist_f[r, c] = 0.0
        heapq.heappush(heap, (0.0, r, c))
    while heap:
        d_cur, r, c = heapq.heappop(heap)
        if d_cur > dist_f[r, c]:
            continue
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS):
                continue
            if passable[nr, nc]:
                step_cost = 1.0
            elif grid[nr, nc] == TILE_WATER:
                step_cost = 2.0
            else:
                continue
            nd = d_cur + step_cost
            if nd < dist_f[nr, nc]:
                dist_f[nr, nc] = nd
                heapq.heappush(heap, (nd, nr, nc))
    out = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    reached = np.isfinite(dist_f)
    out[reached] = np.exp(-dist_f[reached] / np.float32(decay))
    return out
