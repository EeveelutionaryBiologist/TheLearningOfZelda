"""Offline Stage-A snapshot sanity suite & live Goal-1 benchmark runner for Cortex v2.

Usage examples:
  # Stage-A offline 10-case sanity check on gemma4:26b (vague vs guided)
  uv run --offline loz-cortex-bench offline --model gemma4-26b-a4b --prompt-preset guided

  # Live Start -> Sword -> Level 1 -> Triforce -> Start benchmark (n=5 seeds)
  uv run --offline loz-cortex-bench goal1 \\
      --cortex ollama --model gemma4-26b-a4b \\
      --prompt-preset guided --context-mode structured \\
      --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_guided_structured
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from loz_harness.constants import (
    ENEMY_STALFOS,
    GRID_COLS,
    GRID_ROWS,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    SPRITE_PICKUP_OFFSET,
    TILE_BLOCK,
    TILE_OPEN_DOOR,
    TILE_STAIRS_CAVE,
    TILE_WALKABLE,
    TILE_WALL,
    TILE_WATER,
)
from loz_harness.intent import Intent, IntentMode
from loz_harness.replay import save_transcript, verify
from loz_harness.scenario import Scenario
from loz_harness.stepper import ZeldaSession

from .cortex import AlgorithmicCortex, Cortex, CortexDecision, TwoLayerPolicy, run_two_layer_episode
from .hippocampus import Hippocampus, HippocampusSnapshot, WakeTrigger
from .llm_cortex import OllamaClient, OllamaConfig, OllamaCortex, resolve_ollama_config
from .ppo import load_checkpoint_policy

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "stage1b_multi_intent_v1_zobs_v1.pt"
)


# ---------------------------------------------------------------------------
# Stage-A Offline Snapshot Cases (10 Deterministic Zelda Scenarios)
# ---------------------------------------------------------------------------

def _make_obs(
    *,
    is_ow: int = 0,
    col: int = 3,
    row: int = 7,
    tri_col: int = -1,
    tri_row: int = -1,
    has_map: int = 0,
    has_compass: int = 0,
    px: float = 128.0,
    py: float = 148.0,
    hp_half: int = 6,
    max_hp_half: int = 6,
    keys: int = 0,
    bombs: int = 0,
    sword_tier: int = 1,
    fresh_room: bool = True,
    room_elapsed_s: float = 1.0,
    doors: dict[str, tuple[bool, bool, bool, bool]] | None = None,
    enemies: list[tuple[int, float, float]] | None = None,
    pickups: list[tuple[int, float, float]] | None = None,
    grid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    link_hud = np.zeros(39, dtype=np.float32)
    link_hud[0] = px / 256.0
    link_hud[1] = (py - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT)
    link_hud[4] = 1.0 if fresh_room else 0.0
    link_hud[6] = 1.0
    link_hud[9] = 1.0
    link_hud[15] = hp_half / 32.0
    link_hud[16] = max_hp_half / 32.0
    link_hud[17] = 1.0 if (sword_tier > 0 and hp_half == max_hp_half) else 0.0
    link_hud[19] = keys / 16.0
    link_hud[20] = bombs / 16.0
    link_hud[22 + min(3, sword_tier)] = 1.0
    link_hud[38] = room_elapsed_s / 60.0

    exits = np.zeros((5, 6), dtype=np.float32)
    dir_map = {"N": 0, "S": 1, "W": 2, "E": 3}
    if doors:
        for d, (present, is_open, locked, shutter) in doors.items():
            idx = dir_map[d]
            exits[idx, 0] = 1.0 if present else 0.0
            exits[idx, 1] = 1.0 if is_open else 0.0
            exits[idx, 2] = 1.0 if locked else 0.0
            exits[idx, 3] = 1.0 if shutter else 0.0
            exits[idx, 5] = 0.5

    if grid is None:
        grid = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
        grid[0:4, :] = TILE_WALL
        grid[18:22, :] = TILE_WALL
        grid[:, 0:4] = TILE_WALL
        grid[:, 28:32] = TILE_WALL

    enemies_arr = np.zeros((12, 21), dtype=np.float32)
    enemy_mask = np.zeros(12, dtype=np.bool_)
    for i, (eid, ex, ey) in enumerate((enemies or [])[:12]):
        enemies_arr[i, 0] = float(eid)
        enemies_arr[i, 3] = float(np.hypot(ex - px, ey - py)) / 256.0
        enemies_arr[i, 10] = ex / 256.0
        enemies_arr[i, 11] = (ey - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT)
        enemy_mask[i] = True

    pickups_arr = np.zeros((8, 13), dtype=np.float32)
    pickup_mask = np.zeros(8, dtype=np.bool_)
    for i, (item_id, kx, ky) in enumerate((pickups or [])[:8]):
        pickups_arr[i, 0] = float(SPRITE_PICKUP_OFFSET + item_id)
        pickups_arr[i, 3] = float(np.hypot(kx - px, ky - py)) / 256.0
        pickups_arr[i, 10] = kx / 256.0
        pickups_arr[i, 11] = (ky - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT)
        pickup_mask[i] = True

    return {
        "link_hud": link_hud,
        "exits": exits,
        "grid": grid,
        "intent_vec": np.zeros(17, dtype=np.float32),
        "goal_grid": np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32),
        "enemies": enemies_arr,
        "enemy_mask": enemy_mask,
        "hostile": np.zeros((16, 13), dtype=np.float32),
        "hostile_mask": np.zeros(16, dtype=np.bool_),
        "weapons": np.zeros((8, 13), dtype=np.float32),
        "weapon_mask": np.zeros(8, dtype=np.bool_),
        "pickups": pickups_arr,
        "pickup_mask": pickup_mask,
        "allow_move": np.ones(5, dtype=np.bool_),
        "allow_weapon": np.array([True, sword_tier > 0, bombs > 0, False, False, False], dtype=np.bool_),
        "hud_map": np.array([is_ow, col, row, tri_col, tri_row, has_map, has_compass], dtype=np.int16),
    }


@dataclass(frozen=True)
class OfflineCase:
    name: str
    description: str
    snapshot: HippocampusSnapshot
    trigger: WakeTrigger
    check: Callable[[CortexDecision], bool]


def _parse_bool_flag(raw: str) -> bool:
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "y", "on"):
        return True
    if val in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false), got {raw!r}")


def _resolve_vision_mode(cortex_vision: bool, vision_mode: str | None) -> str:
    if vision_mode is not None:
        return str(vision_mode)
    return "on_enter" if cortex_vision else "off"


def build_offline_cases(*, include_images: bool = False) -> list[OfflineCase]:
    """Build 10 deterministic Zelda Stage-A sanity cases (strictly fair snapshots).

    When ``include_images=True``, attaches real NES RGB frames to the matching Overworld
    cases (``01``, ``04``, ``05``, ``10``) so ``offline --cortex-vision=true`` tests vision end-to-end.
    """
    live_screens: dict[str, np.ndarray] = {}
    if include_images:
        sess = ZeldaSession(seed=0, render=True)
        for key, kw in (
            ("0_77", {"power_on": True}),
            ("0_38", {"state": "0_38s_0"}),
            ("0_37", {"state": "0_37e_0"}),
        ):
            sess.reset(seed=0, **kw)
            live_screens[key] = np.asarray(sess.game.screen(), dtype=np.uint8)
    cases: list[OfflineCase] = []

    # 1. Start screen 0:0x77 without sword -> enter cave
    g_start = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
    g_start[0:4, :] = TILE_WALL
    g_start[0, 14:18] = TILE_OPEN_DOOR
    g_start[2:4, 8:10] = TILE_STAIRS_CAVE
    g_start[18:22, :] = TILE_WALL
    hip = Hippocampus()
    tr = hip.observe(_make_obs(
        is_ow=1, col=7, row=7, sword_tier=0, grid=g_start,
        doors={"N": (True, True, False, False), "W": (True, True, False, False), "E": (True, True, False, False)},
    ))
    cases.append(OfflineCase(
        "01_start_enter_sword_cave",
        "Starting screen with sword_tier=0 and cave_mouth -> enter cave",
        hip.snapshot(screen_rgb=live_screens.get("0_77")),
        tr or WakeTrigger.EPISODE_START,
        lambda d: d.intent.mode == IntentMode.GOTO_POINT and d.intent.tx < 96.0 and d.intent.ty < 96.0,
    ))

    # 2. Inside starting cave with Wood Sword -> pickup sword
    g_cave = np.full((GRID_ROWS, GRID_COLS), TILE_WALL, dtype=np.uint8)
    g_cave[6:18, 6:26] = TILE_WALKABLE
    g_cave[18:21, 14:18] = TILE_OPEN_DOOR
    hip = Hippocampus()
    hip.observe(_make_obs(
        is_ow=1, col=7, row=7, sword_tier=0, grid=g_start,
        doors={"N": (True, True, False, False)},
    ))
    hip.record_plan(Intent.goto_point(68.0, 72.0), WakeTrigger.EPISODE_START, label="enter_cave")
    tr = hip.observe(_make_obs(
        is_ow=1, col=7, row=7, sword_tier=0, grid=g_cave,
        doors={"S": (True, True, False, False)},
        pickups=[(0x01, 128.0, 136.0)],
    ))
    cases.append(OfflineCase(
        "02_cave_pickup_sword",
        "Inside starting cave with wood_sword visible -> pickup sword",
        hip.snapshot(),
        tr or WakeTrigger.ROOM_ENTERED,
        lambda d: d.intent.mode == IntentMode.GOTO_POINT and abs(d.intent.tx - 128.0) <= 12.0,
    ))

    # 3. Inside cave AFTER sword acquired -> exit S
    hip.record_plan(Intent.goto_point(128.0, 136.0), WakeTrigger.ROOM_ENTERED, label="pickup_sword")
    tr = hip.observe(_make_obs(
        is_ow=1, col=7, row=7, sword_tier=1, fresh_room=False, grid=g_cave,
        doors={"S": (True, True, False, False)}, pickups=[],
    ))
    cases.append(OfflineCase(
        "03_cave_exit_after_sword",
        "Inside cave after acquiring wood_sword -> exit_edge S",
        hip.snapshot(),
        tr or WakeTrigger.INTENT_COMPLETED,
        lambda d: d.intent.mode == IntentMode.EXIT_EDGE and d.intent.direction == "S",
    ))

    # 4. Overworld 0:0x38 lake shore with bridge heading West -> exit_edge W
    g_bridge = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
    g_bridge[:, :13] = TILE_WATER
    g_bridge[10:12, :13] = TILE_WALKABLE
    g_bridge[10:12, 0] = TILE_OPEN_DOOR
    g_bridge[0, 13:18] = TILE_OPEN_DOOR
    g_bridge[21, 14:18] = TILE_OPEN_DOOR
    hip = Hippocampus()
    hip.observe(_make_obs(
        is_ow=1, col=8, row=4, sword_tier=1,
        doors={"N": (True, True, False, False), "S": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.EPISODE_START, label="go_N")
    tr = hip.observe(_make_obs(
        is_ow=1, col=8, row=3, sword_tier=1, grid=g_bridge,
        doors={"N": (True, True, False, False), "S": (True, True, False, False), "W": (True, True, False, False)},
    ))
    cases.append(OfflineCase(
        "04_overworld_bridge_west",
        "Overworld lake shore (8,3) with bridge_W landmark -> cross bridge W",
        hip.snapshot(screen_rgb=live_screens.get("0_38")),
        tr or WakeTrigger.ROOM_ENTERED,
        lambda d: d.intent.mode == IntentMode.EXIT_EDGE and d.intent.direction == "W",
    ))

    # 5. Overworld 0:0x37 island with dungeon mouth -> enter_cave
    g_island = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
    g_island[:, :2] = TILE_WATER
    g_island[:, 30:] = TILE_WATER
    g_island[10:12, 30:] = TILE_OPEN_DOOR
    g_island[8:10, 14:16] = TILE_STAIRS_CAVE
    hip.record_plan(Intent.exit_edge("W"), WakeTrigger.ROOM_ENTERED, label="cross_bridge")
    tr = hip.observe(_make_obs(
        is_ow=1, col=7, row=3, sword_tier=1, grid=g_island,
        doors={"E": (True, True, False, False)},
    ))
    cases.append(OfflineCase(
        "05_island_enter_dungeon",
        "Island screen (7,3) with unvisited cave_mouth -> enter dungeon",
        hip.snapshot(screen_rgb=live_screens.get("0_37")),
        tr or WakeTrigger.ROOM_ENTERED,
        lambda d: d.intent.mode == IntentMode.GOTO_POINT and abs(d.intent.tx - 116.0) <= 16.0,
    ))

    # 6. Uncleared dungeon room with Stalfos -> combat
    hip = Hippocampus()
    tr = hip.observe(_make_obs(
        is_ow=0, col=3, row=5, sword_tier=1,
        doors={"S": (True, True, False, False), "W": (True, True, False, False), "E": (True, True, False, False)},
        enemies=[(ENEMY_STALFOS, 96.0, 120.0), (ENEMY_STALFOS, 160.0, 120.0), (ENEMY_STALFOS, 128.0, 100.0)],
    ))
    cases.append(OfflineCase(
        "06_dungeon_uncleared_combat",
        "Uncleared dungeon room with 3 Stalfos -> combat",
        hip.snapshot(),
        tr or WakeTrigger.EPISODE_START,
        lambda d: d.intent.mode == IntentMode.COMBAT,
    ))

    # 7. Mid-combat Clock drop -> pickup Clock
    hip.record_plan(Intent.combat(), WakeTrigger.EPISODE_START, label="combat")
    tr = hip.observe(_make_obs(
        is_ow=0, col=3, row=5, sword_tier=1, fresh_room=False,
        doors={"S": (True, True, False, False)},
        enemies=[(ENEMY_STALFOS, 96.0, 120.0), (ENEMY_STALFOS, 160.0, 120.0)],
        pickups=[(0x21, 152.0, 132.0)],
    ))
    cases.append(OfflineCase(
        "07_mid_combat_clock_pickup",
        "Mid-combat HIGH_VALUE_DROP Clock with 2 Stalfos alive -> pickup Clock",
        hip.snapshot(),
        tr or WakeTrigger.HIGH_VALUE_DROP,
        lambda d: d.intent.mode == IntentMode.GOTO_POINT and abs(d.intent.tx - 152.0) <= 12.0,
    ))

    # 8. Cleared dungeon entrance with Compass + key + locked N door toward Triforce -> unlock N (NOT exit S!)
    hip = Hippocampus()
    tr = hip.observe(_make_obs(
        is_ow=0, col=3, row=7, tri_col=6, tri_row=3, has_compass=1, keys=1, sword_tier=1,
        doors={"N": (True, False, True, False), "S": (True, True, False, False)},
        enemies=[],
    ))
    cases.append(OfflineCase(
        "08_dungeon_unlock_north_not_exit_south",
        "Dungeon entrance with key=1 and locked N door (S exits dungeon!) -> exit_edge N",
        hip.snapshot(),
        tr or WakeTrigger.EPISODE_START,
        lambda d: d.intent.mode == IntentMode.EXIT_EDGE and d.intent.direction == "N",
    ))

    # 9. Cleared dungeon room with closed shutter + interior push block -> push_block
    g_puz = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
    g_puz[0:4, :] = TILE_WALL
    g_puz[18:22, :] = TILE_WALL
    g_puz[:, 0:4] = TILE_WALL
    g_puz[:, 28:32] = TILE_WALL
    g_puz[10:12, 12:14] = TILE_BLOCK
    hip = Hippocampus()
    tr = hip.observe(_make_obs(
        is_ow=0, col=2, row=4, sword_tier=1, grid=g_puz,
        doors={"E": (True, False, False, True), "S": (True, True, False, False)},
        enemies=[],
    ))
    cases.append(OfflineCase(
        "09_dungeon_push_block_shutter",
        "Cleared dungeon room with closed SHUTTER E and push block -> push_block",
        hip.snapshot(),
        tr or WakeTrigger.EPISODE_START,
        lambda d: d.intent.mode == IntentMode.PUSH_BLOCK,
    ))

    # 10. Post-Triforce warp back on Overworld island (7,3) -> exit E to return toward start (7,7)
    hip = Hippocampus()
    hip.observe(_make_obs(
        is_ow=1, col=7, row=7, sword_tier=1, grid=g_start,
        doors={"N": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.EPISODE_START)
    hip.observe(_make_obs(
        is_ow=1, col=8, row=3, sword_tier=1, grid=g_bridge,
        doors={"W": (True, True, False, False), "S": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("W"), WakeTrigger.ROOM_ENTERED)
    hip.observe(_make_obs(
        is_ow=1, col=7, row=3, sword_tier=1, grid=g_island,
        doors={"E": (True, True, False, False)},
    ))
    hip.record_plan(Intent.goto_point(116.0, 120.0), WakeTrigger.ROOM_ENTERED)
    hip.observe(_make_obs(
        is_ow=0, col=3, row=7, sword_tier=1,
        doors={"N": (True, True, False, False), "S": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.ROOM_ENTERED)
    hip.observe(_make_obs(
        is_ow=0, col=6, row=3, sword_tier=1,
        doors={"W": (True, True, False, False)},
        pickups=[(0x3F, 120.0, 144.0)],
    ))
    hip.record_plan(Intent.goto_point(120.0, 144.0), WakeTrigger.ROOM_ENTERED)
    tr = hip.observe(_make_obs(
        is_ow=1, col=7, row=3, sword_tier=1, hp_half=8, max_hp_half=8, grid=g_island,
        doors={"E": (True, True, False, False)},
    ))
    cases.append(OfflineCase(
        "10_post_triforce_return_east",
        "Warped back to island (7,3) after Triforce (triforce_warps=1) -> exit_edge E home (NOT re-enter dungeon)",
        hip.snapshot(screen_rgb=live_screens.get("0_37")),
        tr or WakeTrigger.ROOM_ENTERED,
        lambda d: d.intent.mode == IntentMode.EXIT_EDGE and d.intent.direction == "E",
    ))

    return cases


def run_offline_suite(cortex: Cortex, *, verbose: bool = True, include_images: bool = False) -> dict[str, Any]:
    cases = build_offline_cases(include_images=include_images)
    rows: list[dict[str, Any]] = []
    passed = 0
    tot_calls = tot_retries = tot_sch = tot_http = tot_fb = tot_img = 0
    latencies: list[float] = []
    for c in cases:
        cortex.reset()
        t0 = time.perf_counter()
        dec = cortex.plan(c.snapshot, c.trigger)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        ok = bool(c.check(dec))
        passed += int(ok)
        if hasattr(cortex, "stats"):
            st = cortex.stats
            tot_calls += st.calls
            tot_retries += st.retries
            tot_sch += st.schema_errors
            tot_http += st.http_errors
            tot_fb += st.fallbacks
            tot_img += int(getattr(st, "images_sent", 0))
            latencies.extend(st.latencies_ms)
        row = {
            "name": c.name,
            "ok": ok,
            "latency_ms": round(lat_ms, 1),
            "mode": dec.intent.mode.name,
            "dir": dec.intent.direction,
            "target": [round(dec.intent.tx, 1), round(dec.intent.ty, 1)],
            "label": dec.label,
            "reason": dec.reason,
            "has_image": bool((dec.llm or {}).get("has_image", False)),
            "fallback": bool((dec.llm or {}).get("fallback", False)),
        }
        rows.append(row)
        if verbose:
            mark = "PASS" if ok else "FAIL"
            img_tag = " [IMG]" if row["has_image"] else ""
            print(
                f"  [{mark}] {c.name:38s} | {dec.label or dec.intent.mode.name:20s} "
                f"| {lat_ms:6.1f} ms{img_tag} | {dec.reason}"
            )
    stats = (
        {
            "calls": tot_calls,
            "retries": tot_retries,
            "schema_errors": tot_sch,
            "http_errors": tot_http,
            "fallbacks": tot_fb,
            "images_sent": tot_img,
            "latency_ms_p50": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
        }
        if hasattr(cortex, "stats")
        else {}
    )
    summary = {
        "passed": passed,
        "total": len(cases),
        "score_pct": round(100.0 * passed / max(1, len(cases)), 1),
        "cases": rows,
        "cortex_stats": stats,
    }
    if verbose:
        print(f"Stage-A Offline Score: {passed}/{len(cases)} ({summary['score_pct']}%) | stats={stats}")
    return summary


# ---------------------------------------------------------------------------
# Live Goal 1 Benchmark Runner (Start -> Sword -> Level 1 -> Triforce -> Start)
# ---------------------------------------------------------------------------

def _count_backtrack_loops(decision_log: list[dict[str, Any]]) -> int:
    """Count A -> B -> A screen transitions across the episode (a proxy for navigation drift)."""
    locs: list[tuple[Any, ...]] = []
    for row in decision_log:
        loc = tuple(row.get("loc") or ())
        if not locs or locs[-1] != loc:
            locs.append(loc)
    loops = 0
    for i in range(2, len(locs)):
        if locs[i] == locs[i - 2] and locs[i] != locs[i - 1]:
            loops += 1
    return loops


def run_goal1_benchmark(
    *,
    cortex_kind: str,
    checkpoint: str | Path,
    seeds: list[int],
    out_dir: str | Path,
    max_decisions: int = 5000,
    model_spec: str = "gemma4-26b-a4b",
    prompt_preset: str = "vague",
    context_mode: str = "structured",
    room_map_mode: str = "on_stall",
    include_notes: bool = True,
    vision_mode: str = "off",
    vision_scale: int = 1,
    vision_crop_playfield: bool = False,
    rethink_on_milestone: bool = False,
    rethink_use_think: bool = True,
    think: bool | None = None,
    thinking_level: str | None = None,
    history_turns: int = 0,
    cerebellum_device: str | None = None,
    deterministic: bool = False,
    verify_replays: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run live power-on Goal 1 benchmark and save summary, episodes, decision traces, and replays."""
    out_path = Path(out_dir)
    rec_dir = out_path / "recordings"
    out_path.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)

    ollama_cfg: OllamaConfig | None = None
    cer_dev = cerebellum_device or "cpu"
    render_frames = False
    if cortex_kind in ("ollama", "gemini", "deepseek", "openai", "llm"):
        overrides: dict[str, Any] = {
            "prompt_preset": prompt_preset,
            "context_mode": context_mode,
            "room_map_mode": room_map_mode,
            "include_notes": include_notes,
            "vision_mode": vision_mode,
            "vision_scale": int(vision_scale),
            "vision_crop_playfield": bool(vision_crop_playfield),
            "rethink_on_milestone": bool(rethink_on_milestone),
            "rethink_use_think": bool(rethink_use_think),
            "history_turns": history_turns,
        }
        if think is not None:
            overrides["think"] = bool(think)
        if thinking_level is not None:
            overrides["thinking_level"] = str(thinking_level)
        if cortex_kind in ("gemini", "deepseek", "openai"):
            overrides["backend"] = cortex_kind
        ollama_cfg, reg_dev = resolve_ollama_config(model_spec, overrides=overrides)
        if cerebellum_device is None:
            cer_dev = reg_dev
        render_frames = ollama_cfg.vision_mode != "off"
        cortex: Cortex = OllamaCortex(ollama_cfg)
        vis_tag = f":vis={ollama_cfg.vision_mode}" if ollama_cfg.vision_mode != "off" else ""
        th_tag = (
            f":think={ollama_cfg.thinking_level or 'on'}"
            if ollama_cfg.think is True
            else ""
        )
        rt_tag = (
            (":rethink+think" if ollama_cfg.rethink_use_think else ":rethink")
            if ollama_cfg.rethink_on_milestone
            else ""
        )
        cls_map = {
            "gemini": "GeminiCortex",
            "deepseek": "DeepSeekCortex",
            "openai": "OpenAICortex",
            "ollama": "OllamaCortex",
        }
        cls_tag = cls_map.get(ollama_cfg.backend, "LLMCortex")
        cortex_name = f"{cls_tag}({ollama_cfg.model}:{prompt_preset}:{context_mode}{vis_tag}{th_tag}{rt_tag})"
    elif cortex_kind == "algo":
        hint = (7, 3) if prompt_preset == "guided" else None
        cortex = AlgorithmicCortex(overworld_dungeon_hint=hint, return_to_start=True)
        cortex_name = f"AlgorithmicCortex(hint={hint})"
    else:
        raise ValueError(f"Unknown cortex_kind {cortex_kind!r}; use 'ollama', 'gemini', 'deepseek', 'llm', or 'algo'")

    torch_pol = load_checkpoint_policy(checkpoint, device=cer_dev, deterministic=deterministic)
    policy = TwoLayerPolicy(
        torch_pol.net,
        cortex,
        device=cer_dev,
        deterministic=deterministic,
        reset_hidden_on_room=True,
        reset_hidden_on_intent_change=True,
        cortex_name=cortex_name,
        cerebellum_name=Path(checkpoint).stem,
    )

    scenario = Scenario(
        name="goal1_power_on",
        power_on=True,
        max_decisions=int(max_decisions),
        end_on=("death", "time_limit"),
        archetype="goal1",
        primary_enemy="level1_full",
    )

    sess = ZeldaSession(seed=0, render=render_frames)
    episodes_rows: list[dict[str, Any]] = []
    all_decisions_path = out_path / "cortex_decisions.jsonl"
    episodes_path = out_path / "episodes.jsonl"

    t_bench_start = time.perf_counter()
    with all_decisions_path.open("w", encoding="utf-8") as dec_f, episodes_path.open("w", encoding="utf-8") as ep_f:
        for seed in seeds:
            t0 = time.perf_counter()
            res = run_two_layer_episode(
                sess,
                policy,
                scenario,
                seed=seed,
                record=True,
                stop_on_goal1_return=True,
            )
            wall_s = time.perf_counter() - t0
            loops = _count_backtrack_loops(res.decision_log)
            unique_rooms = max(1, res.rooms_visited_ow + res.rooms_visited_dungeon)
            revisit_ratio = round(res.total_room_entries / float(unique_rooms), 2)

            replay_ok = None
            replay_file = rec_dir / f"seed_{seed:02d}.json"
            if res.transcript is not None:
                save_transcript(res.transcript, replay_file)
                if verify_replays:
                    v = verify(res.transcript)
                    replay_ok = bool(v["ok"])

            for row in res.decision_log:
                out_row = {"seed": int(seed)}
                out_row.update(row)
                dec_f.write(json.dumps(out_row) + "\n")
            dec_f.flush()

            ep_row: dict[str, Any] = {
                "seed": int(seed),
                "reason": res.reason,
                "wall_s": round(wall_s, 1),
                "decisions": int(res.decisions),
                "play_s": round(res.play_frames / 60.0, 1),
                "cortex_calls": int(res.cortex_calls),
                "trigger_counts": res.trigger_counts,
                "milestones": res.milestones,
                "milestone_decisions": res.milestone_decisions,
                "rooms_visited_ow": int(res.rooms_visited_ow),
                "rooms_visited_dungeon": int(res.rooms_visited_dungeon),
                "total_room_entries": int(res.total_room_entries),
                "revisit_ratio": revisit_ratio,
                "backtrack_loops": int(loops),
                "total_damage_taken": int(res.total_damage_taken),
                "final_hp_half": int(res.final_hp_half),
                "final_max_hp_half": int(res.final_max_hp_half),
                "final_loc": list(res.final_loc),
                "replay_ok": replay_ok,
                "cortex_stats": res.cortex_stats,
            }
            episodes_rows.append(ep_row)
            ep_f.write(json.dumps(ep_row) + "\n")
            ep_f.flush()

            if verbose:
                m = res.milestones
                m_str = (
                    f"Swd={int(m['got_sword'])} L1={int(m['entered_dungeon'])} "
                    f"Boss={int(m['reached_boss'])} Tri={int(m['got_triforce'])} Ret={int(m['returned_to_start'])}"
                )
                cs = res.cortex_stats or {}
                img_str = f" img={cs.get('images_sent', 0)}" if cs.get("images_sent", 0) > 0 else ""
                rt_str = f" rt={cs.get('milestone_rethinks', 0)}" if cs.get("milestone_rethinks", 0) > 0 else ""
                llm_str = (
                    f" | llm p50={cs.get('latency_ms_p50', 0):.0f}ms err={cs.get('schema_errors', 0)}/{cs.get('http_errors', 0)} fb={cs.get('fallbacks', 0)}{img_str}{rt_str}"
                    if cs
                    else ""
                )
                print(
                    f"  seed={seed:02d} | {res.reason:12s} | {m_str} | dec={res.decisions:4d} ({res.play_frames/60:5.1f}s) "
                    f"| calls={res.cortex_calls:3d} ow={res.rooms_visited_ow:2d} dg={res.rooms_visited_dungeon:2d} "
                    f"loops={loops:2d} dmg={res.total_damage_taken:2d} | wall={wall_s:5.1f}s{llm_str}",
                    flush=True,
                )

    total_wall_s = time.perf_counter() - t_bench_start
    n = max(1, len(episodes_rows))

    def _rate(key: str) -> float:
        return round(100.0 * sum(1 for r in episodes_rows if r["milestones"].get(key)) / n, 1)

    def _med_dec(key: str) -> float | None:
        vals = [r["milestone_decisions"][key] for r in episodes_rows if r["milestone_decisions"].get(key) is not None]
        return round(float(np.median(vals)), 1) if vals else None

    # Aggregate LLM stats across seeds
    llm_agg: dict[str, Any] = {}
    if cortex_kind in ("ollama", "gemini", "deepseek", "openai", "llm"):
        calls_tot = sum((r.get("cortex_stats") or {}).get("calls", 0) for r in episodes_rows)
        ret_tot = sum((r.get("cortex_stats") or {}).get("retries", 0) for r in episodes_rows)
        sch_tot = sum((r.get("cortex_stats") or {}).get("schema_errors", 0) for r in episodes_rows)
        http_tot = sum((r.get("cortex_stats") or {}).get("http_errors", 0) for r in episodes_rows)
        fb_tot = sum((r.get("cortex_stats") or {}).get("fallbacks", 0) for r in episodes_rows)
        ptok_tot = sum((r.get("cortex_stats") or {}).get("prompt_tokens", 0) for r in episodes_rows)
        ctok_tot = sum((r.get("cortex_stats") or {}).get("completion_tokens", 0) for r in episodes_rows)
        img_tot = sum((r.get("cortex_stats") or {}).get("images_sent", 0) for r in episodes_rows)
        rt_tot = sum((r.get("cortex_stats") or {}).get("milestone_rethinks", 0) for r in episodes_rows)
        p50s = [(r.get("cortex_stats") or {}).get("latency_ms_p50", 0.0) for r in episodes_rows if (r.get("cortex_stats") or {}).get("calls", 0) > 0]
        llm_agg = {
            "total_calls": calls_tot,
            "retries": ret_tot,
            "schema_errors": sch_tot,
            "http_errors": http_tot,
            "fallbacks": fb_tot,
            "images_sent": img_tot,
            "milestone_rethinks": rt_tot,
            "prompt_tokens": ptok_tot,
            "completion_tokens": ctok_tot,
            "median_p50_ms": round(float(np.median(p50s)), 1) if p50s else 0.0,
        }

    summary: dict[str, Any] = {
        "cortex_kind": cortex_kind,
        "cortex_name": cortex_name,
        "checkpoint": str(checkpoint),
        "ollama_config": ollama_cfg.to_dict() if ollama_cfg else None,
        "seeds": seeds,
        "max_decisions": int(max_decisions),
        "total_wall_s": round(total_wall_s, 1),
        "milestone_rates_pct": {
            "got_sword": _rate("got_sword"),
            "entered_dungeon": _rate("entered_dungeon"),
            "got_map": _rate("got_map"),
            "got_compass": _rate("got_compass"),
            "got_boomerang": _rate("got_boomerang"),
            "reached_boss": _rate("reached_boss"),
            "got_triforce": _rate("got_triforce"),
            "returned_to_start": _rate("returned_to_start"),
        },
        "milestone_median_decisions": {
            "got_sword": _med_dec("got_sword"),
            "entered_dungeon": _med_dec("entered_dungeon"),
            "reached_boss": _med_dec("reached_boss"),
            "got_triforce": _med_dec("got_triforce"),
            "returned_to_start": _med_dec("returned_to_start"),
        },
        "outcomes": {
            "goal_reached": sum(1 for r in episodes_rows if r["reason"] == "goal_reached"),
            "death": sum(1 for r in episodes_rows if r["reason"] == "death"),
            "time_limit": sum(1 for r in episodes_rows if r["reason"] == "time_limit"),
        },
        "mean_cortex_calls": round(float(np.mean([r["cortex_calls"] for r in episodes_rows])), 1),
        "mean_rooms_ow": round(float(np.mean([r["rooms_visited_ow"] for r in episodes_rows])), 1),
        "mean_rooms_dungeon": round(float(np.mean([r["rooms_visited_dungeon"] for r in episodes_rows])), 1),
        "mean_revisit_ratio": round(float(np.mean([r["revisit_ratio"] for r in episodes_rows])), 2),
        "mean_backtrack_loops": round(float(np.mean([r["backtrack_loops"] for r in episodes_rows])), 1),
        "mean_damage_taken": round(float(np.mean([r["total_damage_taken"] for r in episodes_rows])), 1),
        "llm_aggregate": llm_agg,
        "episodes": episodes_rows,
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"\nSUMMARY [{cortex_name}] ({len(seeds)} seeds, {total_wall_s:.1f}s wall):\n"
            f"  Milestones: {summary['milestone_rates_pct']}\n"
            f"  Med Dec:    {summary['milestone_median_decisions']}\n"
            f"  Outcomes:   {summary['outcomes']} | mean_calls={summary['mean_cortex_calls']} "
            f"ow={summary['mean_rooms_ow']} dg={summary['mean_rooms_dungeon']} "
            f"revisit={summary['mean_revisit_ratio']} loops={summary['mean_backtrack_loops']}\n"
            f"  LLM Agg:    {llm_agg}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="loz-cortex-bench", description="Cortex v2 offline & Goal-1 benchmark runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offline", help="Run 10-case Stage-A deterministic snapshot sanity benchmark")
    p_off.add_argument("--cortex", choices=("ollama", "gemini", "deepseek", "openai", "llm", "algo"), default="ollama")
    p_off.add_argument("--model", default="gemma4-26b-a4b")
    p_off.add_argument("--prompt-preset", choices=("vague", "guided"), default="guided")
    p_off.add_argument("--context-mode", choices=("structured", "minimal", "no_outcomes"), default="structured")
    p_off.add_argument("--room-map-mode", choices=("on_stall", "always", "never"), default="on_stall")
    p_off.add_argument("--no-notes", action="store_true")
    p_off.add_argument(
        "--cortex-vision",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool_flag,
        help="Attach raw NES screenshots to multimodal Cortex calls (e.g. --cortex-vision or --cortex-vision=true)",
    )
    p_off.add_argument("--vision-mode", choices=("off", "on_enter", "always"), default=None)
    p_off.add_argument("--vision-scale", type=int, choices=(1, 2), default=1)
    p_off.add_argument("--vision-crop-playfield", action="store_true")
    p_off.add_argument(
        "--rethink-on-milestone",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool_flag,
        help="Trigger generic Milestone Rethink deliberation on major progression/layer/warp transitions",
    )
    p_off.add_argument(
        "--rethink-use-think",
        nargs="?",
        const=True,
        default=True,
        type=_parse_bool_flag,
        help="Enable model thinking (think=True) during Milestone Rethink calls (default: true)",
    )
    p_off.add_argument(
        "--think",
        nargs="?",
        const=True,
        default=None,
        type=_parse_bool_flag,
        help="Override routine-call thinking mode (true/false)",
    )
    p_off.add_argument(
        "--thinking-level",
        default=None,
        help="Override routine-call thinking level / reasoning_effort (e.g. minimal, low, medium, high)",
    )
    p_off.add_argument("--out", default=None)

    p_g1 = sub.add_parser("goal1", help="Run live power-on Goal 1 benchmark (Start -> L1 -> Start)")
    p_g1.add_argument("--cortex", choices=("ollama", "gemini", "deepseek", "openai", "llm", "algo"), default="ollama")
    p_g1.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p_g1.add_argument("--model", default="gemma4-26b-a4b")
    p_g1.add_argument("--prompt-preset", choices=("vague", "guided"), default="vague")
    p_g1.add_argument("--context-mode", choices=("structured", "minimal", "no_outcomes"), default="structured")
    p_g1.add_argument("--room-map-mode", choices=("on_stall", "always", "never"), default="on_stall")
    p_g1.add_argument("--no-notes", action="store_true")
    p_g1.add_argument(
        "--cortex-vision",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool_flag,
        help="Attach raw NES screenshots on room transitions (e.g. --cortex-vision or --cortex-vision=true)",
    )
    p_g1.add_argument("--vision-mode", choices=("off", "on_enter", "always"), default=None)
    p_g1.add_argument("--vision-scale", type=int, choices=(1, 2), default=1)
    p_g1.add_argument("--vision-crop-playfield", action="store_true")
    p_g1.add_argument(
        "--rethink-on-milestone",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool_flag,
        help="Trigger generic Milestone Rethink deliberation on major progression/layer/warp transitions",
    )
    p_g1.add_argument(
        "--rethink-use-think",
        nargs="?",
        const=True,
        default=True,
        type=_parse_bool_flag,
        help="Enable model thinking (think=True) during Milestone Rethink calls (default: true)",
    )
    p_g1.add_argument(
        "--think",
        nargs="?",
        const=True,
        default=None,
        type=_parse_bool_flag,
        help="Override routine-call thinking mode (true/false)",
    )
    p_g1.add_argument(
        "--thinking-level",
        default=None,
        help="Override routine-call thinking level / reasoning_effort (e.g. minimal, low, medium, high)",
    )
    p_g1.add_argument("--history-turns", type=int, default=0)
    p_g1.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p_g1.add_argument("--max-decisions", type=int, default=5000)
    p_g1.add_argument("--cerebellum-device", default=None)
    p_g1.add_argument("--deterministic", action="store_true")
    p_g1.add_argument("--no-verify", action="store_true")
    p_g1.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    vis_mode = _resolve_vision_mode(bool(args.cortex_vision), args.vision_mode)
    if args.cmd == "offline":
        if args.cortex == "algo":
            hint = (7, 3) if args.prompt_preset == "guided" else None
            cortex: Cortex = AlgorithmicCortex(overworld_dungeon_hint=hint, return_to_start=True)
        else:
            overrides = {
                "prompt_preset": args.prompt_preset,
                "context_mode": args.context_mode,
                "room_map_mode": args.room_map_mode,
                "include_notes": not args.no_notes,
                "vision_mode": vis_mode,
                "vision_scale": args.vision_scale,
                "vision_crop_playfield": args.vision_crop_playfield,
                "rethink_on_milestone": bool(args.rethink_on_milestone),
                "rethink_use_think": bool(args.rethink_use_think),
            }
            if args.think is not None:
                overrides["think"] = bool(args.think)
            if args.thinking_level is not None:
                overrides["thinking_level"] = str(args.thinking_level)
            if args.cortex in ("gemini", "deepseek", "openai"):
                overrides["backend"] = args.cortex
            cfg, _ = resolve_ollama_config(args.model, overrides=overrides)
            cortex = OllamaCortex(cfg)
        summary = run_offline_suite(cortex, verbose=True, include_images=(vis_mode != "off"))
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    elif args.cmd == "goal1":
        run_goal1_benchmark(
            cortex_kind=args.cortex,
            checkpoint=args.checkpoint,
            seeds=list(args.seeds),
            out_dir=args.out,
            max_decisions=args.max_decisions,
            model_spec=args.model,
            prompt_preset=args.prompt_preset,
            context_mode=args.context_mode,
            room_map_mode=args.room_map_mode,
            include_notes=not args.no_notes,
            vision_mode=vis_mode,
            vision_scale=args.vision_scale,
            vision_crop_playfield=args.vision_crop_playfield,
            rethink_on_milestone=bool(args.rethink_on_milestone),
            rethink_use_think=bool(args.rethink_use_think),
            think=args.think,
            thinking_level=args.thinking_level,
            history_turns=args.history_turns,
            cerebellum_device=args.cerebellum_device,
            deterministic=args.deterministic,
            verify_replays=not args.no_verify,
            verbose=True,
        )


if __name__ == "__main__":
    main()
