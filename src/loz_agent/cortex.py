"""Cortex layer: protocol, strictly-fair ``AlgorithmicCortex``, and ``TwoLayerRunner``.

Mirrors ``TrainingOfTheAgent/src/bota_agent/cortex.py`` adapted to NES Zelda 1's multi-layer
world (Overworld + Dungeons + Caves/Cellars), open-door combat, mid-combat tactical drops,
``PUSH_BLOCK`` puzzles, and Cortex-owned B-item inventory control.

STRICT FAIRNESS CONTRACT:
- ``AlgorithmicCortex.plan(snapshot, trigger)`` reads ONLY ``HippocampusSnapshot`` + ``WakeTrigger``.
- Zero hardcoded dungeon room layouts, zero privileged RAM reads, zero enemy HP leaks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import torch

from loz_harness.constants import (
    ENEMY_AQUAMENTUS,
    ENEMY_DODONGO,
    ENEMY_DODONGO2,
    ENEMY_MANHANDLA,
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    REASONS,
    WEAPON_ARROW_B,
    WEAPON_BOMB_B,
    WEAPON_BOOMERANG_B,
    WEAPON_CANDLE_B,
)
from loz_harness.grid import compute_goal_grid
from loz_harness.intent import Intent, IntentMode, encode_intent_vec
from loz_harness.replay import TelemetryRecorder, build_transcript, state_signature
from loz_harness.scenario import Scenario
from loz_harness.stepper import ZeldaSession
from loz_harness.vec_env import _evaluate_end

from .hippocampus import (
    DIR_DELTA,
    DOOR_DIRS,
    Hippocampus,
    HippocampusSnapshot,
    LocationKey,
    OPPOSITE_DIR,
    RoomMemory,
    WakeTrigger,
)
from .model import ControlNet, obs_to_torch


# ---------------------------------------------------------------------------
# Cortex Protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CortexDecision:
    """Output of a single Cortex wake cycle."""

    intent: Intent
    notes: str = ""
    objective: str = ""
    label: str = ""
    reason: str = ""
    thinking: str = ""
    raw: str = ""
    llm: dict[str, Any] | None = None


class Cortex(Protocol):
    """High-level planner invoked only on ``Hippocampus`` wake triggers."""

    def reset(self) -> None: ...

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision: ...


# ---------------------------------------------------------------------------
# AlgorithmicCortex v1 (Strictly Fair Baseline + Reference Planner)
# ---------------------------------------------------------------------------

_MUST_COLLECT_ITEMS = frozenset({
    "room_treasure",
    "triforce",
    "heart_container",
    "key",
    "compass",
    "map",
    "wood_sword",
    "white_sword",
    "magic_sword",
    "wood_boomerang",
    "magic_boomerang",
    "bow",
    "raft",
    "ladder",
    "magic_key",
    "wand",
    "book",
    "recorder",
    "power_bracelet",
})

_BOSS_BOMB_IDS = frozenset({ENEMY_DODONGO, ENEMY_DODONGO2, ENEMY_MANHANDLA})


class AlgorithmicCortex:
    """Deterministic, strictly-fair rule + BFS Cortex over ``HippocampusSnapshot``.

    Zero hardcoded dungeon coordinates or privileged RAM:
    - Overworld: enters the starting sword cave, navigates toward ``overworld_dungeon_hint``
      (optional manual-style Overworld map coordinate, e.g. ``(7, 3)`` for Level 1, or ``None``
      for northward frontier discovery) using live BFS over discovered Overworld screens & spans,
      and BFS-returns to ``ledger.start_loc`` after a Triforce clear warp.
    - Dungeon: clears combat rooms, preempts combat for high-value tactical drops (Clock, Fairy,
      Heart, Bomb, Room Treasure), collects room items, solves cleared closed-shutter / enclosed-
      stairs puzzles via ``PUSH_BLOCK``, and explores via fair BFS + Compass Triforce homing.
    """

    def __init__(
        self,
        *,
        overworld_dungeon_hint: tuple[int, int] | None = (7, 3),
        fight_overworld: bool = False,
        return_to_start: bool = True,
        allow_boss_bombs: bool = True,
        prefer_boomerang: bool = True,
    ) -> None:
        self.overworld_dungeon_hint = overworld_dungeon_hint
        self.fight_overworld = bool(fight_overworld)
        self.return_to_start = bool(return_to_start)
        self.allow_boss_bombs = bool(allow_boss_bombs)
        self.prefer_boomerang = bool(prefer_boomerang)
        self.reset()

    def reset(self) -> None:
        self._last_loc: LocationKey | None = None
        self._skipped_targets: set[tuple[int, int]] = set()
        self._stalled_exits: set[tuple[str, tuple[int, int] | None]] = set()
        self._door_stall_counts: dict[str, int] = {}
        self._stall_count_in_room: int = 0
        self._combat_stalled_in_room: bool = False
        self._recent_rooms: deque[LocationKey] = deque(maxlen=10)
        self._last_entry_from: LocationKey | None = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _on_room_change(self, snap: HippocampusSnapshot) -> None:
        if self._last_loc != snap.current_loc:
            self._last_entry_from = self._last_loc
            self._last_loc = snap.current_loc
            self._skipped_targets.clear()
            self._stalled_exits.clear()
            self._door_stall_counts.clear()
            self._stall_count_in_room = 0
            self._combat_stalled_in_room = False
            self._recent_rooms.append(snap.current_loc)

    def _is_skipped(self, x: float, y: float) -> bool:
        return (int(x) // 16, int(y) // 16) in self._skipped_targets

    def _mark_stalled(self, snap: HippocampusSnapshot) -> None:
        self._stall_count_in_room += 1
        act = snap.active_intent
        if act is None:
            return
        if act.mode == IntentMode.GOTO_POINT:
            self._skipped_targets.add((int(act.tx) // 16, int(act.ty) // 16))
        elif act.mode == IntentMode.EXIT_EDGE and act.direction is not None:
            self._stalled_exits.add((act.direction, act.span))
            self._door_stall_counts[act.direction] = self._door_stall_counts.get(act.direction, 0) + 1
        elif act.mode == IntentMode.COMBAT:
            self._combat_stalled_in_room = True

    def _choose_span(
        self,
        snap: HippocampusSnapshot,
        direction: str,
    ) -> tuple[int, int] | None:
        info = snap.current_doors.get(direction)
        if not info or not info.get("present"):
            return None
        spans: list[tuple[int, int]] = list(info.get("spans") or ())
        if not spans:
            return None
        # Filter out spans that already stalled in this room
        viable = [sp for sp in spans if (direction, sp) not in self._stalled_exits]
        if not viable:
            viable = spans
        if len(viable) == 1:
            return viable[0] if snap.is_overworld else None
        # Pick the span closest to Link along the border axis (most likely directly reachable!)
        px = float(snap.player["x"])
        py = float(snap.player["y"])
        if direction in ("N", "S"):
            link_coord = px / 8.0
        else:
            link_coord = (py - float(GAMEPLAY_START_Y)) / 8.0
        return min(viable, key=lambda sp: abs(0.5 * (sp[0] + sp[1]) - link_coord))

    def _pick_combat_equip(self, snap: HippocampusSnapshot) -> tuple[bool, bool, str | None]:
        """Choose Cortex-owned (allow_b_item, allow_bombs, equip_b_item) for the current encounter."""
        p = snap.player
        bombs = int(p.get("bombs", 0))
        has_bow = bool(p.get("has_bow_arrows", False))
        rupees = int(p.get("rupees", 0))
        boom_tier = int(p.get("boomerang_tier", 0))
        equipped = str(p.get("equipped_b", "none"))

        enemy_ids = {int(e["id"]) for e in snap.current_enemies}
        if enemy_ids & _BOSS_BOMB_IDS and bombs > 0 and self.allow_boss_bombs:
            return False, True, ("bomb" if equipped != "bomb" else None)
        if ENEMY_AQUAMENTUS in enemy_ids:
            if has_bow and rupees > 0:
                return True, False, ("arrow" if equipped != "arrow" else None)
            if bombs >= 2 and self.allow_boss_bombs:
                return False, True, ("bomb" if equipped != "bomb" else None)
            return True, False, None
        if self.prefer_boomerang and boom_tier > 0 and equipped != "boomerang":
            return True, False, "boomerang"
        return True, False, None

    def _select_pickup(
        self,
        snap: HippocampusSnapshot,
        *,
        combat_only: bool = False,
    ) -> dict[str, Any] | None:
        p = snap.player
        hp = int(p.get("hp_half", 6))
        max_hp = int(p.get("max_hp_half", 6))
        bombs = int(p.get("bombs", 0))
        rupees = int(p.get("rupees", 0))
        sword_tier = int(p.get("sword_tier", 0))

        best_score = -1.0
        best_pk: dict[str, Any] | None = None
        for pk in snap.current_pickups:
            if self._is_skipped(pk["x"], pk["y"]):
                continue
            price = int(pk.get("price", 0))
            if price > 0:
                # Don't accidentally waste rupees in Overworld shops unless explicitly needed
                continue
            name = pk["name"]
            dist = float(pk.get("dist", 100.0))
            score = -1.0

            if combat_only:
                if name == "clock" and snap.current_enemies_total >= 2:
                    score = 120.0
                elif name == "fairy" and hp < max_hp:
                    score = 110.0
                elif name == "heart" and (hp <= max(2, max_hp // 2) or (hp == max_hp - 2 and sword_tier > 0)):
                    score = 95.0
                elif name == "bomb" and bombs < 4:
                    score = 85.0
            else:
                if name in _MUST_COLLECT_ITEMS:
                    score = 200.0
                elif name == "fairy" and hp < max_hp:
                    score = 150.0
                elif name == "heart" and hp < max_hp:
                    score = 130.0
                elif name == "bomb" and bombs < 8:
                    score = 110.0
                elif name in ("five_rupees", "rupee") and rupees < 255 and dist <= 96.0:
                    score = 50.0
                elif name == "clock":
                    score = -1.0  # Clock is useless after room is cleared!

            if score > 0.0:
                # Prefer closer item among equal priority
                adj = score - dist * 0.1
                if adj > best_score:
                    best_score = adj
                    best_pk = pk
        return best_pk

    def _select_push_block(self, snap: HippocampusSnapshot) -> tuple[float, float, str] | None:
        """Pick an untried interior 2x2 ``PUSH_BLOCK`` candidate when a shutter or stairs is blocked."""
        rm = snap.current_room_mem
        if not snap.current_blocks or (not rm.has_shutter and not rm.stairs_unreachable):
            return None

        cave_xy = rm.cave_xy
        candidates: list[tuple[float, float, float, str]] = []
        for r0, c0, cx, cy in snap.current_blocks:
            # Order candidate push directions fairly:
            if rm.stairs_unreachable and cave_xy is not None:
                # For enclosed stairs (e.g. 1:0x22 diamond), push blocks near stairs PERPENDICULAR
                # to the stairs vector so we open a corridor instead of jamming the stairs!
                sx, sy = cave_xy
                dx_s = sx - cx
                dy_s = sy - cy
                dist_s = math.hypot(dx_s, dy_s)
                if dist_s > 64.0:
                    continue
                if abs(dx_s) >= abs(dy_s):
                    # West/East of stairs -> push N or S (prefer cardinally aligned West block first)
                    dirs = ("N", "S")
                    aligned = abs(dy_s) <= 8.0
                    pri = (0.0 if aligned else 6.0) + (0.0 if dx_s > 0 else 10.0)
                else:
                    dirs = ("W", "E")
                    pri = 15.0
                for d in dirs:
                    if (r0, c0, d) not in rm.pushed_blocks:
                        candidates.append((pri + dist_s * 0.05, cx, cy, d))
            else:
                # Shutter room (e.g. 1:0x42): prioritize interior leftmost/center blocks pushed N/S/W/E
                pri = float(c0) + abs(r0 - 10) * 0.5
                for d in ("N", "S", "E", "W"):
                    if (r0, c0, d) not in rm.pushed_blocks:
                        candidates.append((pri, cx, cy, d))

        if not candidates:
            return None
        candidates.sort(key=lambda t: t[0])
        _, bx, by, bdir = candidates[0]
        return (bx, by, bdir)

    # ------------------------------------------------------------------
    # Graph BFS over strictly fair Hippocampus world map
    # ------------------------------------------------------------------

    def _bfs_next_dir(
        self,
        snap: HippocampusSnapshot,
        target_pred: Callable[[LocationKey, RoomMemory], bool],
        *,
        allow_locked: bool = False,
        score_fn: Callable[[LocationKey, RoomMemory, int], float] | None = None,
    ) -> tuple[str | None, LocationKey | None]:
        """BFS over the current layer's fair graph; return ``(first_dir, target_loc)``."""
        start = snap.current_loc
        layer = start[0]
        rooms = snap.rooms

        q: deque[tuple[LocationKey, str | None, int]] = deque([(start, None, 0)])
        visited: set[LocationKey] = {start}
        matches: list[tuple[float, str, LocationKey]] = []

        while q:
            loc, first_dir, dist = q.popleft()
            rm = rooms.get(loc)
            if rm is None:
                continue

            if loc != start and target_pred(loc, rm) and first_dir is not None:
                sc = score_fn(loc, rm, dist) if score_fn is not None else float(dist)
                matches.append((sc, first_dir, loc))
                if score_fn is None:
                    return first_dir, loc

            # Only expand doors from rooms we have actually visited (so we know their doors!)
            if rm.state == "seen" and loc != start:
                continue

            for d in DOOR_DIRS:
                dinfo = rm.doors.get(d)
                if not dinfo or not dinfo.get("present"):
                    continue
                is_open = bool(dinfo.get("open", False) or dinfo.get("bombed", False))
                is_locked = bool(dinfo.get("locked", False))
                if not is_open and not (allow_locked and is_locked):
                    continue
                # Skip directions that stalled from the current room
                if loc == start:
                    sp = self._choose_span(snap, d)
                    if (d, sp) in self._stalled_exits and (d, None) in self._stalled_exits:
                        continue
                nb = rm.links.get(d)
                if nb is None:
                    dc, dr = DIR_DELTA[d]
                    nc, nr = loc[1] + dc, loc[2] + dr
                    if 0 <= nc <= 15 and 0 <= nr <= 7:
                        nb = (layer, nc, nr, "main")
                if nb is None or nb[0] != layer or nb in visited:
                    continue
                visited.add(nb)
                q.append((nb, first_dir if first_dir is not None else d, dist + 1))

        if not matches:
            return None, None
        matches.sort(key=lambda t: t[0])
        return matches[0][1], matches[0][2]

    def _emit_exit(
        self,
        snap: HippocampusSnapshot,
        direction: str,
        *,
        label: str,
        reason: str,
        notes: str = "",
    ) -> CortexDecision:
        span = self._choose_span(snap, direction) if snap.is_overworld else None
        intent = Intent.exit_edge(direction, span=span)
        return CortexDecision(intent=intent, notes=notes, label=label, reason=reason)

    # ------------------------------------------------------------------
    # Overworld planning
    # ------------------------------------------------------------------

    def _plan_cave(self, snap: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        pk = self._select_pickup(snap, combat_only=False)
        if pk is not None:
            return CortexDecision(
                intent=Intent.goto_point(pk["x"], pk["y"]),
                notes=f"Grab {pk['name']} in cave",
                label=f"grab_{pk['name']}",
                reason=f"Free cave item {pk['name']} visible at ({pk['x']:.0f},{pk['y']:.0f})",
            )
        # Wait briefly for Old Man text scroll on initial cave entry (Wood Sword appears ~10 dec later)
        if snap.room_elapsed_s < 1.8 and trigger in (WakeTrigger.ROOM_ENTERED, WakeTrigger.EPISODE_START):
            return CortexDecision(
                intent=Intent.goto_point(120.0, 152.0),
                notes="Wait for cave gift to appear",
                label="cave_wait_gift",
                reason="Approaching cave center while waiting for gift/shop items to reveal",
            )
        return CortexDecision(
            intent=Intent.exit_edge("S", span=(14, 17)),
            notes="Exit cave south",
            label="exit_cave",
            reason="Cave cleared/empty -> exit South",
        )

    def _plan_cellar(self, snap: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        pk = self._select_pickup(snap, combat_only=False)
        if pk is not None:
            return CortexDecision(
                intent=Intent.goto_point(pk["x"], pk["y"]),
                notes=f"Grab {pk['name']} in cellar",
                label=f"cellar_{pk['name']}",
                reason=f"Collecting {pk['name']} in dungeon cellar",
            )
        return CortexDecision(
            intent=Intent.goto_point(48.0, 80.0),
            notes="Climb cellar ladder out",
            label="exit_cellar",
            reason="Cellar empty -> climb top-left ladder out",
        )

    def _plan_overworld(self, snap: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        rm = snap.current_room_mem
        col, row = snap.current_loc[1], snap.current_loc[2]
        sword_tier = int(snap.player.get("sword_tier", 0))

        # Phase A: Grab starting sword first if we don't have one yet (never leave swordless!)
        if sword_tier == 0 and not snap.ledger.has_sword_ever:
            if rm.cave_xy is not None and not rm.cave_visited:
                if trigger == WakeTrigger.STALLED and self._stall_count_in_room % 2 == 1:
                    # Brief pull-down unstick below the cave mouth, then re-enter on next completion
                    return CortexDecision(
                        intent=Intent.goto_point(rm.cave_xy[0], min(200.0, rm.cave_xy[1] + 32.0)),
                        notes="Unstick below sword cave mouth",
                        label="unstick_sword_cave",
                        reason="Stalled entering sword cave -> brief pull-down then retry",
                    )
                return CortexDecision(
                    intent=Intent.goto_point(rm.cave_xy[0], rm.cave_xy[1]),
                    notes="Enter starting cave for Wood Sword",
                    label="enter_sword_cave",
                    reason=f"No sword yet -> enter cave at ({rm.cave_xy[0]:.0f},{rm.cave_xy[1]:.0f})",
                )

        # Phase C: After Triforce warp, return to starting Overworld screen
        if self.return_to_start and snap.ledger.triforce_warps > 0 and snap.ledger.start_loc is not None:
            target = snap.ledger.start_loc
            if snap.current_loc == target:
                return CortexDecision(
                    intent=Intent.goto_point(128.0, 148.0),
                    notes="Goal 1 complete: returned to start with Triforce!",
                    label="goal1_complete",
                    reason="Returned to start screen after clearing Dungeon 1",
                )
            d, _ = self._bfs_next_dir(snap, lambda loc, _rm: loc == target)
            if d is not None:
                return self._emit_exit(
                    snap,
                    d,
                    label=f"return_start_{d}",
                    reason=f"BFS return to start ({target[1]:x},{target[2]:x}) via {d}",
                    notes=f"Return to start via {d}",
                )
            # Fallback: Manhattan-guided frontier toward start
            tc, tr = target[1], target[2]
            d2, dest = self._bfs_next_dir(
                snap,
                lambda loc, m: m.state == "seen",
                score_fn=lambda loc, _m, dist: dist + 1.5 * (abs(loc[1] - tc) + abs(loc[2] - tr)),
            )
            if d2 is not None:
                return self._emit_exit(
                    snap,
                    d2,
                    label=f"return_explore_{d2}",
                    reason=f"Exploring back toward start via {d2} -> {dest}",
                )

        # Phase B: Find & enter Dungeon 1
        hint = self.overworld_dungeon_hint
        if rm.cave_xy is not None and not rm.cave_visited and not self._is_skipped(*rm.cave_xy):
            if hint is None or (col, row) == hint:
                return CortexDecision(
                    intent=Intent.goto_point(rm.cave_xy[0], rm.cave_xy[1]),
                    notes=f"Enter dungeon entrance at ({col:x},{row:x})",
                    label="enter_dungeon",
                    reason=f"Reached dungeon entrance at ({col:x},{row:x}); walking into mouth",
                )

        # If we already discovered a dungeon entrance room on Overworld (e.g. re-entering after retreat), BFS to it
        for loc, m in snap.rooms.items():
            if (
                loc[0] == "overworld"
                and loc[3] == "main"
                and m.cave_kind == "dungeon"
                and m.cave_target is not None
                and m.cave_target[0] not in snap.ledger.cleared_dungeons
            ):
                if loc == snap.current_loc and m.cave_xy is not None:
                    return CortexDecision(
                        intent=Intent.goto_point(m.cave_xy[0], m.cave_xy[1]),
                        notes="Re-enter dungeon",
                        label="reenter_dungeon",
                        reason="Re-entering known uncleared dungeon",
                    )
                d_re, _ = self._bfs_next_dir(snap, lambda l, _m, tgt=loc: l == tgt)
                if d_re is not None:
                    return self._emit_exit(
                        snap,
                        d_re,
                        label=f"route_dungeon_{d_re}",
                        reason=f"Routing to known dungeon entrance via {d_re}",
                    )

        # Optional Overworld combat if enabled (off by default: faster & safer to run through Overworld)
        if self.fight_overworld and snap.current_enemies_total > 0:
            allow_b, allow_bombs, eq = self._pick_combat_equip(snap)
            return CortexDecision(
                intent=Intent.combat(allow_b_item=allow_b, allow_bombs=allow_bombs, equip_b_item=eq),
                label="ow_combat",
                reason="Clearing Overworld enemies",
            )

        # BFS toward best frontier Overworld screen (biased toward hint or North)
        target_c, target_r = hint if hint is not None else (col, 0)
        d, dest = self._bfs_next_dir(
            snap,
            lambda loc, m: m.state == "seen" or (hint is not None and (loc[1], loc[2]) == hint and not m.cave_visited),
            score_fn=lambda loc, _m, dist: dist + 2.0 * (abs(loc[1] - target_c) + abs(loc[2] - target_r)),
        )
        if d is not None:
            return self._emit_exit(
                snap,
                d,
                label=f"ow_nav_{d}",
                reason=f"Overworld BFS via {d} toward {dest}",
                notes=f"Overworld {d} toward ({target_c:x},{target_r:x})",
            )

        return self._fallback_exit(snap, prefix="ow_fallback")

    # ------------------------------------------------------------------
    # Dungeon planning (100% fair BFS + Compass + Tactical Drops + PushBlock)
    # ------------------------------------------------------------------

    def _plan_dungeon(self, snap: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        rm = snap.current_room_mem
        keys = int(snap.player.get("keys", 0))

        # 1. Active enemies in dungeon room
        if snap.current_enemies_total > 0:
            only_wallmasters = all(bool(e.get("is_wallmaster", False)) for e in snap.current_enemies)
            has_exit = any(
                info.get("present")
                and (info.get("open") or info.get("bombed") or (keys > 0 and info.get("locked")))
                for info in snap.current_doors.values()
            )
            skip_combat = (
                has_exit
                and not rm.has_shutter
                and (only_wallmasters or self._combat_stalled_in_room)
            )
            if not skip_combat:
                # Mid-combat high-value timed drop preemption (Clock, Fairy, Heart, Bomb)
                hv_pk = self._select_pickup(snap, combat_only=True)
                if hv_pk is not None and trigger in (
                    WakeTrigger.HIGH_VALUE_DROP,
                    WakeTrigger.PICKUP_APPEARED,
                    WakeTrigger.INTENT_COMPLETED,
                ):
                    return CortexDecision(
                        intent=Intent.goto_point(hv_pk["x"], hv_pk["y"]),
                        notes=f"Mid-combat grab {hv_pk['name']}",
                        label=f"combat_grab_{hv_pk['name']}",
                        reason=f"Preempting COMBAT to collect {hv_pk['name']} at ({hv_pk['x']:.0f},{hv_pk['y']:.0f})",
                    )
                allow_b, allow_bombs, eq = self._pick_combat_equip(snap)
                return CortexDecision(
                    intent=Intent.combat(allow_b_item=allow_b, allow_bombs=allow_bombs, equip_b_item=eq),
                    notes=f"Fight {snap.current_enemies_total} enemies",
                    label="dungeon_combat",
                    reason=f"Clearing {snap.current_enemies_total} visible enemies",
                )

        # 2. Room is clear: collect visible pickups first (Keys, Map, Compass, Boomerang, Heart Container, Triforce!)
        pk = self._select_pickup(snap, combat_only=False)
        if pk is not None:
            return CortexDecision(
                intent=Intent.goto_point(pk["x"], pk["y"]),
                notes=f"Collect {pk['name']}",
                label=f"grab_{pk['name']}",
                reason=f"Collecting {pk['name']} at ({pk['x']:.0f},{pk['y']:.0f})",
            )

        # 3. Cleared room with closed shutter or enclosed stairs -> try PUSH_BLOCK!
        push_cand = self._select_push_block(snap)
        if push_cand is not None:
            bx, by, bdir = push_cand
            return CortexDecision(
                intent=Intent.push_block(bx, by, bdir),
                notes=f"Push block ({bx:.0f},{by:.0f}) {bdir}",
                label=f"push_block_{bdir}",
                reason=(
                    "Enclosed stairs detected" if rm.stairs_unreachable else "Closed shutter after clear"
                )
                + f" -> PUSH_BLOCK ({bx:.0f},{by:.0f}) {bdir}",
            )

        # 4. Accessible unvisited interior stairs -> descend into cellar (e.g. Bow cellar)
        if rm.cave_xy is not None and not rm.cave_visited and not rm.stairs_unreachable and not self._is_skipped(*rm.cave_xy):
            return CortexDecision(
                intent=Intent.goto_point(rm.cave_xy[0], rm.cave_xy[1]),
                notes="Enter dungeon stairs/cellar",
                label="enter_cellar",
                reason=f"Descending unvisited stairs at ({rm.cave_xy[0]:.0f},{rm.cave_xy[1]:.0f})",
            )

        # 5. Dungeon Graph BFS:
        # 5a. If Compass reveals Triforce room and it is currently reachable (using open + keyable doors if keys > 0), go straight there!
        tri = snap.triforce_coord
        if tri is not None:
            tri_loc: LocationKey = (snap.current_loc[0], tri[0], tri[1], "main")
            d_tri, _ = self._bfs_next_dir(
                snap,
                lambda loc, _m: loc == tri_loc,
                allow_locked=(keys > 0),
            )
            if d_tri is not None:
                return self._emit_exit(
                    snap,
                    d_tri,
                    label=f"to_triforce_{d_tri}",
                    reason=f"Compass Triforce ({tri[0]:x},{tri[1]:x}) reachable -> go {d_tri}",
                    notes=f"Route to Triforce via {d_tri}",
                )

        # 5a-2. With Compass & keys > 0: if an adjacent LOCKED door moves strictly closer to the
        # blinking Triforce room (e.g. 1:0x43 E toward (6,3)), unlock it before wandering off-axis!
        if tri is not None and keys > 0:
            cur_md = abs(snap.current_loc[1] - tri[0]) + abs(snap.current_loc[2] - tri[1])
            best_lock_d: str | None = None
            best_lock_md = cur_md
            for d in DOOR_DIRS:
                dinfo = snap.current_doors.get(d)
                if not dinfo or not dinfo.get("present") or not dinfo.get("locked"):
                    continue
                if self._door_stall_counts.get(d, 0) >= 2:
                    continue
                dc, dr = DIR_DELTA[d]
                nc, nr = snap.current_loc[1] + dc, snap.current_loc[2] + dr
                nb_md = abs(nc - tri[0]) + abs(nr - tri[1])
                if nb_md < best_lock_md:
                    best_lock_md = nb_md
                    best_lock_d = d
            if best_lock_d is not None:
                return self._emit_exit(
                    snap,
                    best_lock_d,
                    label=f"unlock_toward_tri_{best_lock_d}",
                    reason=f"Compass Triforce ({tri[0]:x},{tri[1]:x}) closer via locked {best_lock_d} (keys={keys})",
                    notes=f"Unlock {best_lock_d} toward Triforce",
                )

        # 5b. Nearest unvisited room reachable via OPEN doors (collect Keys/Map/Compass before spending keys)
        def _frontier_score(loc: LocationKey, _m: RoomMemory, dist: int) -> float:
            if tri is not None:
                return dist + 0.35 * (abs(loc[1] - tri[0]) + abs(loc[2] - tri[1]))
            return float(dist)

        d_open, dest_open = self._bfs_next_dir(
            snap,
            lambda loc, m: m.state == "seen",
            allow_locked=False,
            score_fn=_frontier_score,
        )
        if d_open is not None:
            return self._emit_exit(
                snap,
                d_open,
                label=f"explore_open_{d_open}",
                reason=f"BFS to unvisited open room {dest_open} via {d_open}",
                notes=f"Explore open {d_open}",
            )

        # 5c. Nearest room with known uncollected treasure/item or uncleared enemies (e.g. skipped earlier)
        d_rem, dest_rem = self._bfs_next_dir(
            snap,
            lambda loc, m: (
                m.state != "seen"
                and (
                    any(p["name"] in _MUST_COLLECT_ITEMS for p in m.pickups_seen)
                    or (m.saw_enemies and not m.cleared_all_enemies)
                )
            ),
            allow_locked=False,
        )
        if d_rem is not None:
            return self._emit_exit(
                snap,
                d_rem,
                label=f"revisit_clear_{d_rem}",
                reason=f"BFS back to uncleared/item room {dest_rem} via {d_rem}",
            )

        # 5d. Spend a Key: nearest unvisited room behind a LOCKED door (preferring direction toward Compass Triforce)
        if keys > 0:
            d_key, dest_key = self._bfs_next_dir(
                snap,
                lambda loc, m: m.state == "seen" or (tri is not None and (loc[1], loc[2]) == tri),
                allow_locked=True,
                score_fn=_frontier_score,
            )
            if d_key is not None:
                return self._emit_exit(
                    snap,
                    d_key,
                    label=f"unlock_door_{d_key}",
                    reason=f"Keys={keys} -> unlock path toward {dest_key} via {d_key}",
                    notes=f"Use key via {d_key}",
                )

        # 5e. Nearest room with an untried push-block puzzle or unvisited stairs
        d_puz, dest_puz = self._bfs_next_dir(
            snap,
            lambda loc, m: (
                m.state != "seen"
                and (
                    (m.has_shutter or m.stairs_unreachable) and len(m.blocks) > 0
                    or (m.cave_xy is not None and not m.cave_visited and not m.stairs_unreachable)
                )
            ),
            allow_locked=(keys > 0),
        )
        if d_puz is not None:
            return self._emit_exit(
                snap,
                d_puz,
                label=f"to_puzzle_{d_puz}",
                reason=f"Routing to puzzle/stairs room {dest_puz} via {d_puz}",
            )

        return self._fallback_exit(snap, prefix="dungeon_fallback")

    def _fallback_exit(self, snap: HippocampusSnapshot, *, prefix: str) -> CortexDecision:
        """Loop-breaking fallback when all preferred targets are exhausted or stalled."""
        keys = int(snap.player.get("keys", 0))
        # On first stall in a room, pull briefly toward room center to unstick from a wall/corner
        if self._stall_count_in_room == 1 and snap.active_intent is not None and snap.active_intent.mode != IntentMode.GOTO_POINT:
            return CortexDecision(
                intent=Intent.goto_point(128.0, 148.0),
                notes="Unstick toward room center",
                label=f"{prefix}_unstick",
                reason="Stalled on exit -> brief unstick toward room center",
            )

        # Choose an open (or keyable) door not recently entered from, heavily penalizing stalled doors
        candidates: list[tuple[int, str]] = []
        has_open_door = any(
            info.get("present") and (info.get("open") or info.get("bombed"))
            for d, info in snap.current_doors.items()
            if not (
                not snap.is_overworld
                and d == "S"
                and snap.current_loc == snap.ledger.dungeon_entrance_room.get(snap.current_loc[0])
            )
        )
        for d in DOOR_DIRS:
            info = snap.current_doors.get(d)
            if not info or not info.get("present"):
                continue
            is_open = bool(info.get("open", False) or info.get("bombed", False))
            can_pass = is_open or (keys > 0 and bool(info.get("locked", False)))
            if not can_pass:
                continue
            # Avoid leaving the dungeon back to Overworld while we haven't cleared it!
            if (
                not snap.is_overworld
                and d == "S"
                and snap.current_loc == snap.ledger.dungeon_entrance_room.get(snap.current_loc[0])
            ):
                continue
            nb = snap.current_room_mem.links.get(d)
            nb_rm = snap.rooms.get(nb) if nb is not None else None
            visits = nb_rm.visit_count if nb_rm is not None else 0
            recency_pen = 30 if (nb is not None and nb == self._last_entry_from) else 0
            locked_pen = 80 if (not is_open and has_open_door) else 0
            stalled_pen = 200 * self._door_stall_counts.get(d, 0)
            candidates.append((visits + recency_pen + locked_pen + stalled_pen, d))

        if candidates:
            candidates.sort(key=lambda t: t[0])
            best_d = candidates[0][1]
            return self._emit_exit(
                snap,
                best_d,
                label=f"{prefix}_{best_d}",
                reason=f"Fallback exit via least-visited door {best_d}",
            )

        return CortexDecision(
            intent=Intent.combat(),
            label=f"{prefix}_combat",
            reason="No traversable exits found -> fallback COMBAT",
        )

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def plan(self, snapshot: HippocampusSnapshot, trigger: WakeTrigger) -> CortexDecision:
        self._on_room_change(snapshot)
        if trigger == WakeTrigger.STALLED:
            self._mark_stalled(snapshot)

        if snapshot.in_cave:
            return self._plan_cave(snapshot, trigger)
        if snapshot.in_cellar:
            return self._plan_cellar(snapshot, trigger)
        if snapshot.is_overworld:
            return self._plan_overworld(snapshot, trigger)
        return self._plan_dungeon(snapshot, trigger)


# ---------------------------------------------------------------------------
# Two-Layer Policy & Episode Runner (Hippocampus + Cortex + ControlNet)
# ---------------------------------------------------------------------------

def _recompute_intent_obs(
    obs: Mapping[str, np.ndarray],
    intent: Intent,
) -> dict[str, np.ndarray]:
    """Update fair ``intent_vec``, ``goal_grid``, and ``allow_weapon`` in-place copy for a new ``Intent``."""
    out = dict(obs)
    link_hud = obs["link_hud"]
    px = float(link_hud[0]) * 256.0
    py = float(link_hud[1]) * float(PLAYFIELD_HEIGHT) + float(PLAYFIELD_Y_OFFSET)
    has_ladder = bool(link_hud[37] > 0.5)
    has_key = bool(round(float(link_hud[19]) * 16.0) > 0)
    out["intent_vec"] = encode_intent_vec(intent, px, py)
    out["goal_grid"] = compute_goal_grid(
        obs["grid"],
        intent,
        has_ladder=has_ladder,
        has_key=has_key,
    )
    # Apply Cortex weapon authorization flags fairly
    allow_weapon = obs["allow_weapon"].copy()
    if not intent.allow_bombs and intent.mode != IntentMode.BOMB_POINT:
        allow_weapon[WEAPON_BOMB_B] = False
    if not intent.allow_b_item:
        allow_weapon[WEAPON_BOOMERANG_B] = False
        allow_weapon[WEAPON_ARROW_B] = False
        allow_weapon[WEAPON_CANDLE_B] = False
    out["allow_weapon"] = allow_weapon
    return out


class TwoLayerPolicy:
    """Single-session Two-Layer Controller: ``Hippocampus`` + ``Cortex`` + ``ControlNet``.

    Handles:
    - Event-driven Cortex wakes with ``TelemetryRecorder`` logging.
    - Fair ``intent_vec`` / ``goal_grid`` recomputation immediately on Cortex plan changes.
    - GRU hidden-state reset on room transitions (``reset_hidden_on_room=True``).
    - Cortex-owned B-item equipping via ``session.equip_item(..., via_menu=True)``.
    """

    def __init__(
        self,
        cerebellum: ControlNet,
        cortex: Cortex,
        *,
        hippocampus: Hippocampus | None = None,
        device: str | torch.device = "cpu",
        deterministic: bool = False,
        reset_hidden_on_room: bool = True,
        reset_hidden_on_intent_change: bool = True,
        cortex_name: str | None = None,
        cerebellum_name: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.cerebellum = cerebellum.to(self.device)
        self.cerebellum.eval()
        self.cortex = cortex
        self.hippocampus = hippocampus if hippocampus is not None else Hippocampus()
        self.deterministic = bool(deterministic)
        self.reset_hidden_on_room = bool(reset_hidden_on_room)
        self.reset_hidden_on_intent_change = bool(reset_hidden_on_intent_change)
        self.cortex_name = cortex_name or type(cortex).__name__
        self.cerebellum_name = cerebellum_name or "ControlNet"
        self.telemetry = TelemetryRecorder(
            cortex_name=self.cortex_name,
            cerebellum_name=self.cerebellum_name,
        )
        self.intent: Intent = Intent.combat()
        self._hidden: torch.Tensor | None = None
        self.cortex_calls: int = 0
        self.trigger_counts: dict[str, int] = {}
        self.last_decision: CortexDecision | None = None
        self.decision_log: list[dict[str, Any]] = []

    def reset(self, seed: int = 0) -> None:
        self.hippocampus.reset()
        self.cortex.reset()
        self.telemetry.clear()
        self.intent = Intent.combat()
        self._hidden = self.cerebellum.initial_hidden(1, device=self.device)
        self.cortex_calls = 0
        self.trigger_counts.clear()
        self.last_decision = None
        self.decision_log.clear()
        torch.manual_seed(int(seed))

    @torch.no_grad()
    def act(
        self,
        obs: Mapping[str, np.ndarray],
        *,
        session: ZeldaSession | None = None,
        frame: int = 0,
        decision_idx: int = 0,
        menu_swaps_out: list[list[Any]] | None = None,
    ) -> tuple[int, int, Intent]:
        """Run Layer 2 (Hippocampus + event-driven Cortex) then Layer 1 (ControlNet)."""
        trigger = self.hippocampus.observe(obs)

        # Drain Hippocampus memory-write events into TelemetryRecorder
        for ev in self.hippocampus.drain_memory_events():
            self.telemetry.record_hippocampus(
                frame=frame,
                decision=decision_idx,
                op=ev["op"],
                summary=ev["summary"],
                level=int(ev.get("level", 0)),
                room=ev.get("room"),
                data=ev.get("data"),
            )

        # Reset Cerebellum GRU hidden state on room transitions (matches single-room training)
        if self.reset_hidden_on_room and self.hippocampus.last_room_entered and trigger != WakeTrigger.EPISODE_START:
            self._hidden = self.cerebellum.initial_hidden(1, device=self.device)

        if trigger is not None:
            # Backfill closed outcome onto previous decision_log entry before logging the new one
            closed = self.hippocampus.last_closed_record
            if closed is not None and self.decision_log:
                prev_entry = self.decision_log[-1]
                if prev_entry.get("outcome") in (None, "active"):
                    prev_entry["outcome"] = closed.outcome
                    prev_entry["elapsed_s"] = round(closed.elapsed_s, 2)
                    prev_entry["dmg_delta"] = int(closed.dmg_delta)
                    prev_entry["hp_after"] = closed.hp_after
                    if closed.loc_after is not None:
                        prev_entry["loc_after"] = list(closed.loc_after)
                    if closed.items_gained:
                        prev_entry["items_gained"] = list(closed.items_gained)

            screen_rgb: np.ndarray | None = None
            if session is not None and bool(getattr(self.cortex, "wants_vision", False)):
                try:
                    screen_rgb = np.asarray(session.game.screen(), dtype=np.uint8)
                except Exception:
                    screen_rgb = None

            snap = self.hippocampus.snapshot(screen_rgb=screen_rgb)
            dec = self.cortex.plan(snap, trigger)
            prev_mode = self.intent.mode
            had_milestones = bool(snap.milestone_events)
            was_fallback = bool(dec.llm and dec.llm.get("fallback"))
            self.hippocampus.record_plan(
                dec.intent,
                trigger,
                notes=dec.notes,
                objective=dec.objective,
                allow_objective_update=had_milestones,
                preserve_milestones=(had_milestones and was_fallback),
                label=dec.label,
            )
            self.intent = dec.intent
            if self.reset_hidden_on_intent_change and dec.intent.mode != prev_mode:
                self._hidden = self.cerebellum.initial_hidden(1, device=self.device)
            self.last_decision = dec
            self.cortex_calls += 1
            self.trigger_counts[trigger.value] = self.trigger_counts.get(trigger.value, 0) + 1

            log_row: dict[str, Any] = {
                "call_idx": int(self.cortex_calls),
                "decision_idx": int(decision_idx),
                "clock_s": round(snap.clock_s, 2),
                "loc": list(snap.current_loc),
                "landmarks": list(snap.current_room_mem.landmarks),
                "trigger": trigger.value,
                "enemies_total": int(snap.current_enemies_total),
                "hp_half": int(snap.player.get("hp_half", 0)),
                "max_hp_half": int(snap.player.get("max_hp_half", 0)),
                "keys": int(snap.player.get("keys", 0)),
                "bombs": int(snap.player.get("bombs", 0)),
                "intent": dec.intent.to_dict(),
                "label": dec.label,
                "reason": dec.reason,
                "objective": self.hippocampus.objective,
                "notes": dec.notes,
                "outcome": "active",
            }
            if dec.objective:
                log_row["objective_written"] = dec.objective
            if dec.thinking:
                log_row["thinking"] = dec.thinking
                log_row["thinking_chars"] = len(dec.thinking)
            if dec.llm:
                log_row["llm"] = dict(dec.llm)
            self.decision_log.append(log_row)

            self.telemetry.record_cortex(
                frame=frame,
                decision=decision_idx,
                trigger=trigger.value,
                intent=dec.intent,
                level=0 if snap.is_overworld else 1,
                room=[int(snap.current_loc[1]), int(snap.current_loc[2])],
                label=dec.label or None,
                reason=dec.reason or None,
                thinking=dec.thinking or None,
                notes=dec.notes or None,
                raw=dec.raw or None,
                llm=dec.llm,
            )
            for ev in self.hippocampus.drain_memory_events():
                self.telemetry.record_hippocampus(
                    frame=frame,
                    decision=decision_idx,
                    op=ev["op"],
                    summary=ev["summary"],
                    level=int(ev.get("level", 0)),
                    room=ev.get("room"),
                    data=ev.get("data"),
                )

            # Cortex-owned B-item menu swap (Cerebellum never presses START)
            if (
                session is not None
                and dec.intent.equip_b_item is not None
                and dec.intent.equip_b_item != snap.player.get("equipped_b")
            ):
                mf = session.equip_item(dec.intent.equip_b_item, via_menu=True)
                if mf > 0 and menu_swaps_out is not None:
                    menu_swaps_out.append([int(decision_idx), str(dec.intent.equip_b_item)])

        # Recompute fair intent_vec & goal_grid for ControlNet and forward pass
        obs_for_net = _recompute_intent_obs(obs, self.intent)
        batched = {k: v[np.newaxis, ...] for k, v in obs_for_net.items()}
        t_obs = obs_to_torch(batched, self.device)
        act_t, _, _, _, next_h = self.cerebellum.act_step(
            t_obs, self._hidden, deterministic=self.deterministic
        )
        self._hidden = next_h
        act_np = act_t.cpu().numpy()[0]
        return int(act_np[0]), int(act_np[1]), self.intent


@dataclass
class EpisodeRunResult:
    """Rich summary + optional verified replay transcript from ``run_two_layer_episode``."""

    seed: int
    reason: str
    decisions: int
    play_frames: int
    total_frames: int
    cortex_calls: int
    trigger_counts: dict[str, int]
    milestones: dict[str, Any]
    rooms_visited_ow: int
    rooms_visited_dungeon: int
    final_hp_half: int
    final_max_hp_half: int
    final_loc: LocationKey
    transcript: dict[str, Any] | None = None
    milestone_decisions: dict[str, int | None] = field(default_factory=dict)
    total_room_entries: int = 0
    total_damage_taken: int = 0
    decision_log: list[dict[str, Any]] = field(default_factory=list)
    cortex_stats: dict[str, Any] | None = None


def run_two_layer_episode(
    session: ZeldaSession,
    policy: TwoLayerPolicy,
    scenario: Scenario,
    *,
    seed: int = 0,
    record: bool = True,
    stop_on_goal1_return: bool = True,
) -> EpisodeRunResult:
    """Run a complete two-layer episode on ``ZeldaSession`` and optionally build a v1 transcript."""
    policy.reset(seed=seed)
    init_out = session.reset(
        state=scenario.state,
        power_on=scenario.power_on,
        boot_delay=scenario.boot_delay,
        randomize_rng=scenario.randomize_rng,
        ram_overrides=scenario.ram_overrides,
        health_half=scenario.health_half,
        max_containers=scenario.max_containers,
        seed=seed,
        intent=scenario.initial_intent,
    )
    obs = init_out.obs
    pr = init_out.privileged.probe
    prev_loc = (int(pr[10]), int(pr[11]), int(pr[12]))

    actions: list[list[int]] = []
    menu_swaps: list[list[Any]] = []

    milestones: dict[str, Any] = {
        "got_sword": bool(int(pr[5]) > 0),
        "entered_dungeon": bool(int(pr[10]) > 0),
        "got_map": False,
        "got_compass": False,
        "got_boomerang": False,
        "reached_boss": False,
        "got_triforce": bool(int(pr[9]) > 0),
        "returned_to_start": False,
    }
    milestone_decisions: dict[str, int | None] = {
        "got_sword": 0 if milestones["got_sword"] else None,
        "entered_dungeon": 0 if milestones["entered_dungeon"] else None,
        "got_map": None,
        "got_compass": None,
        "got_boomerang": None,
        "reached_boss": None,
        "got_triforce": 0 if milestones["got_triforce"] else None,
        "returned_to_start": None,
    }
    start_ow_loc = (int(pr[10]), int(pr[11]), int(pr[12]))
    reason = "time_limit"
    total_damage_taken = 0
    prev_hp_half = int(pr[3])

    for step_idx in range(scenario.max_decisions):
        move_face, use_weapon, active_intent = policy.act(
            obs,
            session=session,
            frame=int(session.episode_total_frames),
            decision_idx=step_idx,
            menu_swaps_out=menu_swaps,
        )
        actions.append([move_face, use_weapon])
        out = session.step_15hz(move_face, use_weapon, intent=active_intent)
        obs = out.obs
        pr = out.privileged.probe

        hp_now = int(pr[3])
        if hp_now < prev_hp_half:
            total_damage_taken += prev_hp_half - hp_now
        prev_hp_half = hp_now

        # Update Goal 1 milestones (privileged observer metrics only — never fed to policy!)
        if not milestones["got_sword"] and int(pr[5]) > 0:
            milestones["got_sword"] = True
            milestone_decisions["got_sword"] = step_idx + 1
        if not milestones["entered_dungeon"] and int(pr[10]) > 0:
            milestones["entered_dungeon"] = True
            milestone_decisions["entered_dungeon"] = step_idx + 1
        if not milestones["got_map"] and int(obs["hud_map"][5]) != 0:
            milestones["got_map"] = True
            milestone_decisions["got_map"] = step_idx + 1
        if not milestones["got_compass"] and int(obs["hud_map"][6]) != 0:
            milestones["got_compass"] = True
            milestone_decisions["got_compass"] = step_idx + 1
        if not milestones["got_boomerang"] and int(np.argmax(obs["link_hud"][30:33])) > 0:
            milestones["got_boomerang"] = True
            milestone_decisions["got_boomerang"] = step_idx + 1
        if not milestones["reached_boss"] and int(pr[10]) == 1 and int(pr[11]) == 0x35:
            milestones["reached_boss"] = True
            milestone_decisions["reached_boss"] = step_idx + 1
        if not milestones["got_triforce"] and int(pr[9]) > 0:
            milestones["got_triforce"] = True
            milestone_decisions["got_triforce"] = step_idx + 1
        if (
            milestones["got_triforce"]
            and (int(pr[10]), int(pr[11]), int(pr[12])) == start_ow_loc
        ):
            milestones["returned_to_start"] = True
            milestone_decisions["returned_to_start"] = step_idx + 1
            if stop_on_goal1_return:
                reason = "goal_reached"
                break

        term, trunc, reason_idx = _evaluate_end(
            out,
            scenario,
            session.episode_decisions,
            intent=scenario.initial_intent,
            prev_loc=prev_loc,
        )
        prev_loc = (int(pr[10]), int(pr[11]), int(pr[12]))
        if term or trunc:
            reason = REASONS[reason_idx]
            break

    # Close the final decision_log outcome cleanly
    if policy.decision_log and policy.decision_log[-1].get("outcome") == "active":
        policy.decision_log[-1]["outcome"] = f"episode_end:{reason}"
        policy.decision_log[-1]["loc_after"] = list(policy.hippocampus.current_loc)
        policy.decision_log[-1]["hp_after"] = int(pr[3])

    hip = policy.hippocampus
    rooms_ow = sum(1 for k, rm in hip.rooms.items() if k[0] == "overworld" and k[3] == "main" and rm.visit_count > 0)
    rooms_dg = sum(1 for k, rm in hip.rooms.items() if k[0].startswith("dungeon@") and k[3] == "main" and rm.visit_count > 0)
    total_entries = sum(int(rm.visit_count) for rm in hip.rooms.values() if rm.visit_count > 0)

    cortex_stats = None
    if hasattr(policy.cortex, "stats") and hasattr(policy.cortex.stats, "summary"):
        cortex_stats = policy.cortex.stats.summary()

    transcript: dict[str, Any] | None = None
    if record:
        sig = state_signature(session.game.ram(), session.episode_play_frames, session.episode_decisions)
        result_meta = {
            "reason": reason,
            "decisions": int(session.episode_decisions),
            "play_frames": int(session.episode_play_frames),
            "total_frames": int(session.episode_total_frames),
            "milestones": dict(milestones),
            "milestone_decisions": dict(milestone_decisions),
            "cortex_calls": int(policy.cortex_calls),
            "rooms_visited_ow": int(rooms_ow),
            "rooms_visited_dungeon": int(rooms_dg),
            "total_room_entries": int(total_entries),
            "total_damage_taken": int(total_damage_taken),
        }
        if cortex_stats is not None:
            result_meta["cortex_stats"] = cortex_stats
        transcript = build_transcript(
            scenario=scenario,
            seed=seed,
            actions=actions,
            result=result_meta,
            signature=sig,
            policy_name=f"{policy.cortex_name}+{policy.cerebellum_name}",
            telemetry=policy.telemetry.to_dict(),
            menu_swaps=menu_swaps if menu_swaps else None,
        )

    return EpisodeRunResult(
        seed=seed,
        reason=reason,
        decisions=int(session.episode_decisions),
        play_frames=int(session.episode_play_frames),
        total_frames=int(session.episode_total_frames),
        cortex_calls=int(policy.cortex_calls),
        trigger_counts=dict(policy.trigger_counts),
        milestones=milestones,
        rooms_visited_ow=rooms_ow,
        rooms_visited_dungeon=rooms_dg,
        final_hp_half=int(pr[3]),
        final_max_hp_half=int(pr[4]),
        final_loc=hip.current_loc,
        transcript=transcript,
        milestone_decisions=milestone_decisions,
        total_room_entries=total_entries,
        total_damage_taken=total_damage_taken,
        decision_log=[dict(r) for r in policy.decision_log],
        cortex_stats=cortex_stats,
    )
