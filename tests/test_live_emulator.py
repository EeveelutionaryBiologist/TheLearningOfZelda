"""Live emulator integration & parity tests over ``triforce._native.Game``.

Requires *The Legend of Zelda (USA)* Rev 0 (PRG0) ROM (payload SHA-1
``a12d74c73a0481599a5d832361d168f4737bbcf6``), which ``triforce._native`` and all
1,306 saved ``.state`` files target. Skips cleanly if a non-PRG0 ROM is present.
"""
from __future__ import annotations

import numpy as np
import pytest

from loz_harness._native_loader import load_native
from loz_harness.constants import (
    ADDR_OBJ_DIR,
    ADDR_SELECTED_ITEM,
    MOVE_E,
    MOVE_IDLE,
    MOVE_N,
    MOVE_S,
    MOVE_W,
    RAM_DIR_W,
    WEAPON_BOMB_B,
    WEAPON_BOOMERANG_B,
    WEAPON_NONE,
    WEAPON_SWORD_A,
)
from loz_harness.env import LozEnv
from loz_harness.obs import zobs_v1_gym_space
from loz_harness.scenario import goal0_sanity_scenario, goal1_power_on_scenario
from loz_harness.stepper import ZeldaSession
from loz_harness.task import Goal0CombatTask, ScenarioTask
from loz_harness.vec_env import LozVecEnv


def _require_valid_rom() -> None:
    try:
        native = load_native()
        native.Game(seed=0, render=False, look_ahead=False, route=None)
    except Exception as exc:
        pytest.skip(f"Live NES ROM (USA Rev 0 / PRG0) unavailable: {exc}")


@pytest.mark.integration
def test_live_session_load_step_and_rgb_capture() -> None:
    _require_valid_rom()
    sess = ZeldaSession(seed=42, render=True)
    out0 = sess.reset("1_53s_0", health_half=4, max_containers=3, ram_overrides={"sword": 1}, seed=42)
    space = zobs_v1_gym_space()
    assert space.contains(out0.obs)
    assert out0.rgb_4f is not None and out0.rgb_4f.shape == (4, 240, 256, 3)
    assert int(out0.rgb_4f.sum()) > 0
    assert out0.obs["link_hud"][4] == 1.0  # fresh_room == 1 on reset
    assert out0.obs["link_hud"][17] == 0.0  # sub-full HP -> no sword beams

    out1 = sess.step_15hz(MOVE_E, WEAPON_NONE)
    assert space.contains(out1.obs)
    assert out1.play_frames == 4
    assert out1.obs["link_hud"][4] == 0.0
    assert out1.rgb_4f is not None and out1.rgb_4f.shape == (4, 240, 256, 3)


@pytest.mark.integration
def test_live_cortex_equip_item_and_zero_cerebellum_menu_spam() -> None:
    _require_valid_rom()
    sess = ZeldaSession(seed=7, render=False)
    sess.reset(
        "1_53s_0",
        health_half=6,
        max_containers=3,
        ram_overrides={"sword": 1, "bombs": 4, "regular_boomerang": 1, "selected_item": 0},
        seed=7,
    )
    assert int(sess.game.ram()[ADDR_SELECTED_ITEM]) == 0

    # Cerebellum step_15hz NEVER opens START submenu even if an unequipped B-weapon is passed!
    out_step = sess.step_15hz(MOVE_IDLE, WEAPON_BOMB_B)
    assert out_step.menu_frames == 0
    assert out_step.play_frames == 4
    assert int(sess.game.ram()[ADDR_SELECTED_ITEM]) == 0  # still Boomerang!

    # Cortex equip_item() executes the deterministic START-submenu swap with 0 gameplay frames charged
    menu_frames = sess.equip_item("bomb", via_menu=True)
    assert menu_frames > 0
    assert int(sess.game.ram()[ADDR_SELECTED_ITEM]) == 1  # Bombs now equipped
    assert sess.room_play_frames == 4  # menu_frames NOT charged to room clock!


@pytest.mark.integration
def test_live_turn_align_helper_turns_before_stabbing() -> None:
    _require_valid_rom()
    sess = ZeldaSession(seed=11, render=False)
    sess.reset("1_53s_0", health_half=4, max_containers=3, ram_overrides={"sword": 1}, seed=11)
    # Step North into the room interior (past South doorway border band), then East, then turn-stab West
    for _ in range(4):
        sess.step_15hz(MOVE_N, WEAPON_NONE)
    sess.step_15hz(MOVE_E, WEAPON_NONE)
    sess.step_15hz(MOVE_E, WEAPON_NONE)
    sess.step_15hz(MOVE_W, WEAPON_SWORD_A)
    assert int(sess.game.ram()[ADDR_OBJ_DIR]) == RAM_DIR_W


@pytest.mark.integration
def test_live_loz_env_and_multiworker_vec_env() -> None:
    _require_valid_rom()
    env = LozEnv(ScenarioTask(goal0_sanity_scenario("1_53s_0")))
    try:
        obs, _ = env.reset(seed=99)
        assert env.observation_space.contains(obs)
        for _ in range(10):
            obs, r, term, trunc, info = env.step([MOVE_IDLE, WEAPON_SWORD_A])
            assert env.observation_space.contains(obs)
            if term or trunc:
                break
    finally:
        env.close()

    vec = LozVecEnv(num_envs=4, task=Goal0CombatTask(), workers=2, seed=123)
    try:
        obs, _ = vec.reset(seed=123)
        assert obs["link_hud"].shape == (4, 39)
        for _ in range(25):
            actions = np.zeros((4, 2), dtype=np.int64)
            actions[:, 0] = MOVE_E
            obs, rewards, term, trunc, info = vec.step(actions)
            assert rewards.shape == (4,)
            assert obs["enemies"].shape == (4, 12, 21)
    finally:
        vec.close()


@pytest.mark.integration
def test_live_power_on_boot() -> None:
    _require_valid_rom()
    env = LozEnv(ScenarioTask(goal1_power_on_scenario(boot_delay=0, max_decisions=50)))
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        # Starts at Overworld 0:0x77 -> hud_map [is_ow=1, col=7, row=7, ...]
        assert list(obs["hud_map"][:3]) == [1, 7, 7]
    finally:
        env.close()


@pytest.mark.integration
def test_live_cave_entry_skips_descent_and_text_scroll_for_clean_exit() -> None:
    """Entering a cave skips uncontrollable stair descent and text-scroll freeze ($AC & 0x40)."""
    _require_valid_rom()
    from loz_harness.constants import ADDR_MODE, ADDR_OBJ_STATUS, MODE_CAVE, MOVE_N, MOVE_S, MOVE_W, WEAPON_NONE

    sess = ZeldaSession(seed=0)
    sess.reset(power_on=True, seed=0)
    # Walk from 0:0x77 spawn (120, 141) to cave mouth (64, 77): West then North
    entered_out = None
    for step in range(80):
        ram = sess.game.ram()
        lx, ly = int(ram[0x70]), int(ram[0x84])
        mv = MOVE_W if lx > 66 else MOVE_N
        out = sess.step_15hz(mv, WEAPON_NONE)
        if int(sess.game.ram()[ADDR_MODE]) == MODE_CAVE:
            entered_out = out
            break
    assert entered_out is not None, "Failed to enter starting cave at 0:0x77"
    ram = sess.game.ram()
    # Immediately inside cave: Link is controllable ($AC & 0x40 == 0), 0 ghost enemies, wood_sword visible!
    assert (int(ram[ADDR_OBJ_STATUS]) & 0x40) == 0
    assert int(entered_out.obs["enemy_mask"].sum()) == 0
    assert int(entered_out.obs["pickup_mask"].sum()) >= 1
    assert entered_out.skip_frames >= 60

    # Pressing S immediately exits the cave cleanly within a few steps and arms cave-mouth hysteresis
    exited = False
    for _ in range(10):
        out = sess.step_15hz(MOVE_S, WEAPON_NONE)
        if int(sess.game.ram()[ADDR_MODE]) != MODE_CAVE:
            exited = True
            # Hysteresis latch blocks immediately walking N back into the cave mouth
            assert bool(out.obs["allow_move"][MOVE_N]) is False
            break
    assert exited, "Failed to exit cave cleanly with MOVE_S"
