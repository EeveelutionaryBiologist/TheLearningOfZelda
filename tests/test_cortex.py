"""Unit and live NES integration tests for Hippocampus, AlgorithmicCortex, and TwoLayerPolicy."""
from __future__ import annotations

import numpy as np
import pytest

from loz_agent import (
    AlgorithmicCortex,
    ControlNet,
    Hippocampus,
    ModelConfig,
    TwoLayerPolicy,
    WakeTrigger,
    run_two_layer_episode,
)
from loz_harness.constants import (
    ENEMY_STALFOS,
    GAMEPLAY_START_Y,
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
)
from loz_harness.intent import Intent, IntentMode
from loz_harness.replay import verify
from loz_harness.scenario import Scenario
from loz_harness.stepper import ZeldaSession


def _synthetic_obs(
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
    fresh_room: bool = False,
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
    link_hud[6] = 1.0  # facing S
    link_hud[9] = 1.0  # normal pose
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
        "allow_weapon": np.array([True, True, False, False, False, False], dtype=np.bool_),
        "hud_map": np.array([is_ow, col, row, tri_col, tri_row, has_map, has_compass], dtype=np.int16),
    }


def test_hippocampus_mid_combat_clock_preemption_and_post_clear_ignore() -> None:
    hip = Hippocampus()
    cortex = AlgorithmicCortex()

    # Start in a dungeon room with 3 Stalfos -> Cortex picks COMBAT
    obs0 = _synthetic_obs(
        is_ow=0,
        col=3,
        row=5,
        doors={"S": (True, True, False, False)},
        enemies=[(ENEMY_STALFOS, 96.0, 120.0), (ENEMY_STALFOS, 160.0, 120.0), (ENEMY_STALFOS, 128.0, 100.0)],
        fresh_room=True,
    )
    tr0 = hip.observe(obs0)
    assert tr0 == WakeTrigger.EPISODE_START
    dec0 = cortex.plan(hip.snapshot(), tr0)
    assert dec0.intent.mode == IntentMode.COMBAT
    hip.record_plan(dec0.intent, tr0, notes=dec0.notes)

    # A Clock (0x21) drops while 2 enemies remain -> MUST fire HIGH_VALUE_DROP and preempt with GOTO_POINT!
    obs1 = _synthetic_obs(
        is_ow=0,
        col=3,
        row=5,
        doors={"S": (True, True, False, False)},
        enemies=[(ENEMY_STALFOS, 96.0, 120.0), (ENEMY_STALFOS, 160.0, 120.0)],
        pickups=[(0x21, 152.0, 132.0)],
    )
    tr1 = hip.observe(obs1)
    assert tr1 == WakeTrigger.HIGH_VALUE_DROP
    dec1 = cortex.plan(hip.snapshot(), tr1)
    assert dec1.intent.mode == IntentMode.GOTO_POINT
    assert dec1.intent.tx == pytest.approx(152.0, abs=1.0)
    assert dec1.intent.ty == pytest.approx(132.0, abs=1.0)

    # Conversely, if room is cleared (0 enemies) and only a Clock sits on the floor, Cortex ignores it and exits!
    hip.reset()
    cortex.reset()
    obs_clear = _synthetic_obs(
        is_ow=0,
        col=3,
        row=5,
        doors={"S": (True, True, False, False), "N": (True, True, False, False)},
        enemies=[],
        pickups=[(0x21, 152.0, 132.0)],
        fresh_room=True,
    )
    tr_c = hip.observe(obs_clear)
    dec_c = cortex.plan(hip.snapshot(), tr_c)
    assert dec_c.intent.mode == IntentMode.EXIT_EDGE


def test_hippocampus_triforce_warp_and_return_to_start_bfs() -> None:
    hip = Hippocampus()
    cortex = AlgorithmicCortex(overworld_dungeon_hint=(7, 3), return_to_start=True)

    # 1. Start on Overworld 0:0x77 (col=7, row=7), walk North to 0:0x67, then enter Dungeon at 0:0x37
    ow_grid = np.full((GRID_ROWS, GRID_COLS), TILE_WALKABLE, dtype=np.uint8)
    ow_grid[0, 10:20] = TILE_OPEN_DOOR
    ow_grid[21, 10:20] = TILE_OPEN_DOOR

    obs_start = _synthetic_obs(
        is_ow=1, col=7, row=7, sword_tier=1, fresh_room=True,
        doors={"N": (True, True, False, False)}, grid=ow_grid,
    )
    hip.observe(obs_start)
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.EPISODE_START)

    obs_mid = _synthetic_obs(
        is_ow=1, col=7, row=6, sword_tier=1, fresh_room=True,
        doors={"N": (True, True, False, False), "S": (True, True, False, False)}, grid=ow_grid,
    )
    hip.observe(obs_mid)
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.ROOM_ENTERED)

    # Enter Dungeon 1 entrance room (3, 7), then boss/triforce room (6, 3)
    obs_dg_ent = _synthetic_obs(
        is_ow=0, col=3, row=7, sword_tier=1, fresh_room=True,
        doors={"N": (True, True, False, False), "S": (True, True, False, False)},
    )
    hip.observe(obs_dg_ent)
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.ROOM_ENTERED)

    obs_dg_tri = _synthetic_obs(
        is_ow=0, col=6, row=3, sword_tier=1, fresh_room=True,
        doors={"W": (True, True, False, False)},
        pickups=[(0x3F, 120.0, 144.0)],
    )
    hip.observe(obs_dg_tri)
    hip.record_plan(Intent.goto_point(120.0, 144.0), WakeTrigger.ROOM_ENTERED)

    # Warp directly back to Overworld (7, 6) at full HP -> fair Triforce warp detected!
    obs_warp = _synthetic_obs(
        is_ow=1, col=7, row=6, sword_tier=1, hp_half=6, max_hp_half=6, fresh_room=True,
        doors={"N": (True, True, False, False), "S": (True, True, False, False)}, grid=ow_grid,
    )
    tr_w = hip.observe(obs_warp)
    assert tr_w == WakeTrigger.ROOM_ENTERED
    assert hip.ledger.triforce_warps == 1

    # Cortex must immediately BFS South back toward start_loc (7, 7)!
    dec_ret = cortex.plan(hip.snapshot(), tr_w)
    assert dec_ret.intent.mode == IntentMode.EXIT_EDGE
    assert dec_ret.intent.direction == "S"


def test_cortex_emits_push_block_on_live_bow_room_1_22() -> None:
    """Live NES state 1_22c_0: cleared diamond stairs room triggers PUSH_BLOCK N/S on west block."""
    sess = ZeldaSession(seed=0)
    out = sess.reset(state="1_22c_0", seed=0)

    hip = Hippocampus()
    cortex = AlgorithmicCortex()
    tr = hip.observe(out.obs)
    assert tr == WakeTrigger.EPISODE_START
    snap = hip.snapshot()
    assert snap.current_room_mem.stairs_unreachable is True
    assert len(snap.current_blocks) > 0

    dec = cortex.plan(snap, tr)
    assert dec.intent.mode == IntentMode.PUSH_BLOCK
    assert dec.intent.direction in ("N", "S")  # NEVER pushes East into the stairs!
    # West diamond block is at rows 10..11, cols 12..13 -> sprite top-left (96, 136)
    assert dec.intent.tx == pytest.approx(96.0, abs=1.0)
    assert dec.intent.ty == pytest.approx(136.0, abs=1.0)


def test_directional_push_block_and_bomb_point_termination() -> None:
    """PUSH_BLOCK succeeds ONLY on exact commanded direction and fails on wrong direction."""
    from loz_harness.constants import MOVE_N, REASON_EXITED_ROOM, REASON_GOAL_REACHED, WEAPON_BOMB_B
    from loz_harness.task import make_task
    from loz_harness.vec_env import _evaluate_end

    sess = ZeldaSession(seed=0)

    # 1. Command PUSH_BLOCK N on 1_22c_0 -> pushing N succeeds (REASON_GOAL_REACHED)
    it_n = Intent.push_block(96.0, 136.0, "N")
    sc_n = Scenario(name="push_n_ok", state="1_22c_0", max_decisions=40, end_on=("death", "goal_reached", "exited_room"), initial_intent=it_n)
    o0 = sess.reset(state="1_22c_0", seed=0, intent=it_n)
    init_g = o0.obs["grid"].copy()
    init_ex = o0.obs["exits"].copy()
    reason_ok = 0
    for step in range(1, 30):
        out = sess.step_15hz(MOVE_N, 0, intent=it_n)
        term, _, r = _evaluate_end(out, sc_n, step, intent=it_n, init_grid=init_g, init_exits=init_ex)
        if term:
            reason_ok = r
            break
    assert reason_ok == REASON_GOAL_REACHED

    # 2. Command PUSH_BLOCK S on 1_22c_0, but push N -> MUST fail (REASON_EXITED_ROOM, wrong direction!)
    it_s = Intent.push_block(96.0, 136.0, "S")
    sc_s = Scenario(name="push_s_wrong", state="1_22c_0", max_decisions=40, end_on=("death", "goal_reached", "exited_room"), initial_intent=it_s)
    o0 = sess.reset(state="1_22c_0", seed=0, intent=it_s)
    init_g = o0.obs["grid"].copy()
    init_ex = o0.obs["exits"].copy()
    reason_wrong = 0
    for step in range(1, 30):
        out = sess.step_15hz(MOVE_N, 0, intent=it_s)
        term, _, r = _evaluate_end(out, sc_s, step, intent=it_s, init_grid=init_g, init_exits=init_ex)
        if term:
            reason_wrong = r
            break
    assert reason_wrong == REASON_EXITED_ROOM

    # 3. Verify PushBombTask and Stage1bMultiIntentTask instantiate and sample cleanly
    pb_task = make_task("push_bomb", adaptive=True)
    s1b_task = make_task("stage1b_multi_intent", adaptive=True)
    rng = np.random.default_rng(0)
    seen_dirs = set()
    seen_modes = set()
    for i in range(60):
        sc = pb_task.scenario(rng, 0, i)
        seen_modes.add(sc.initial_intent.mode)
        if sc.initial_intent.mode == IntentMode.PUSH_BLOCK:
            seen_dirs.add(sc.initial_intent.direction)
    assert IntentMode.PUSH_BLOCK in seen_modes
    assert IntentMode.BOMB_POINT in seen_modes
    assert seen_dirs == {"N", "S", "W", "E"}
    assert s1b_task.scenario(rng, 0, 0).state is not None


def test_live_cave_detection_and_two_layer_replay_verify() -> None:
    """Live power-on TwoLayerPolicy run records Cortex/Hippocampus telemetry and passes replay.verify()."""
    sess = ZeldaSession(seed=0)
    net = ControlNet(ModelConfig(core="gru"))
    cortex = AlgorithmicCortex(overworld_dungeon_hint=(7, 3))
    pol = TwoLayerPolicy(net, cortex, device="cpu", deterministic=True)
    sc = Scenario(
        name="smoke_two_layer",
        power_on=True,
        max_decisions=20,
        end_on=("death",),
        initial_intent=Intent.combat(),
    )
    res = run_two_layer_episode(sess, pol, sc, seed=0, record=True)
    assert res.decisions == 20
    assert res.cortex_calls >= 1
    assert res.transcript is not None
    assert "telemetry" in res.transcript
    assert len(res.transcript["telemetry"]["events"]) >= 2

    # Replay must verify bit-for-bit deterministically!
    v = verify(res.transcript)
    assert v["ok"] is True, f"TwoLayer replay verification failed: {v}"
