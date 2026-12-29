"""Unit tests for zobs_v1 fairness, Vision parity, geometry, submenu, and Goal 0 sampling."""
from __future__ import annotations

import numpy as np
import pytest

from loz_harness.baselines import make_baseline
from loz_harness.constants import (
    ADDR_BOMB1_ANIM,
    ADDR_CUR_OPENED_DOORS,
    ADDR_HEARTS_AND_CONTAINERS,
    ADDR_INV_ARROWS,
    ADDR_INV_BOMBS,
    ADDR_INV_BOW,
    ADDR_INV_COMPASS,
    ADDR_INV_SWORD,
    ADDR_INV_WOOD_BOOMERANG,
    ADDR_LEVEL,
    ADDR_LINK_GRID_OFFSET,
    ADDR_MODE,
    ADDR_OBJ_DIR,
    ADDR_OBJ_HEALTH,
    ADDR_OBJ_ID,
    ADDR_OBJ_INVINCIBILITY,
    ADDR_OBJ_METASTATE,
    ADDR_OBJ_STATUS,
    ADDR_OBJ_X,
    ADDR_OBJ_Y,
    ADDR_PARTIAL_HEARTS,
    ADDR_ROOM_ID,
    ADDR_SELECTED_ITEM,
    ADDR_SWORD_ANIM,
    ADDR_SWORD_BLOCKED,
    ADDR_SWORD_BLOCKED_LONG,
    ENEMY_BLUE_GEL,
    ENEMY_GREEN_GEL,
    ENEMY_RED_LEEVER,
    ENEMY_STALFOS,
    ENEMY_WALLMASTER,
    ENEMY_ZOL,
    ENEMY_ZORA,
    MODE_GAMEPLAY,
    MOVE_E,
    MOVE_IDLE,
    MOVE_N,
    MOVE_S,
    MOVE_W,
    OBJ_BOULDER,
    OBJ_BOULDER_SET,
    PRG_ATTR_OFFSETS,
    PRG_TRIFORCE_ROOM,
    RAM_DIR_E,
    RAM_DIR_N,
    RAM_DIR_S,
    RAM_DIR_W,
    TILE_LAYOUT_OFFSET,
    TILE_OPEN_DOOR,
    TILE_WALKABLE,
    TILE_WALL,
    WEAPON_BOMB_B,
    WEAPON_BOOMERANG_B,
    WEAPON_SWORD_A,
)
from loz_harness.grid import DOOR_CELLS, DOOR_TYPE_BOMB, DOOR_TYPE_WALL, compute_goal_grid, extract_fair_grid_and_exits
from loz_harness.intent import Intent
from loz_harness.obs import (
    EVENT_NAMES,
    DirectEngineExtractor,
    PrivilegedTracker,
    compute_effective_enemy_hp,
    zobs_v1_gym_space,
)
from loz_harness.scenario import GOAL0_BUCKETS, discover_states_for_prefix, sample_goal0_loadout
from loz_harness.stepper import SEARCH_LEFT, SEARCH_RIGHT, submenu_search, submenu_way
from loz_harness.task import Goal0CombatTask


def _blank_ram(*, level: int = 1, room: int = 0x53, hp_containers: int = 3, hp_filled: int = 2, partial: int = 0xFF) -> np.ndarray:
    ram = np.zeros(0x2800, dtype=np.uint8)
    ram[ADDR_LEVEL] = level
    ram[ADDR_MODE] = MODE_GAMEPLAY
    ram[ADDR_ROOM_ID] = room
    ram[ADDR_OBJ_X] = 128
    ram[ADDR_OBJ_Y] = 148
    ram[ADDR_OBJ_DIR] = RAM_DIR_E
    ram[ADDR_INV_SWORD] = 1
    ram[ADDR_HEARTS_AND_CONTAINERS] = ((hp_containers - 1) << 4) | (hp_filled & 0x0F)
    ram[ADDR_PARTIAL_HEARTS] = partial
    # Fill PlayAreaTiles with walkable dungeon floor ($74 is first unwalkable; $00 is walkable)
    ram[TILE_LAYOUT_OFFSET : TILE_LAYOUT_OFFSET + 32 * 22] = 0x00
    return ram


def test_zobs_v1_space_contains_extracted_obs() -> None:
    ram = _blank_ram()
    ext = DirectEngineExtractor()
    obs = ext.extract(
        ram=ram,
        move_mask_4=np.array([True, True, True, True]),
        intent=Intent.combat(),
        room_elapsed_s=1.5,
        fresh_room=True,
    )
    space = zobs_v1_gym_space()
    assert space.contains(obs)
    assert obs["link_hud"].shape == (39,)
    assert obs["exits"].shape == (5, 6)
    assert obs["grid"].shape == (22, 32)
    assert obs["intent_vec"].shape == (17,)
    assert obs["goal_grid"].shape == (22, 32)
    assert obs["enemies"].shape == (12, 21)
    assert obs["hostile"].shape == (16, 13)
    assert obs["weapons"].shape == (8, 13)
    assert obs["pickups"].shape == (8, 13)
    assert obs["hud_map"].shape == (7,)


def test_hidden_enemy_hp_and_rng_never_leak_into_zobs_v1() -> None:
    ram1 = _blank_ram()
    ram1[ADDR_OBJ_ID + 1] = ENEMY_STALFOS
    ram1[ADDR_OBJ_X + 1] = 160
    ram1[ADDR_OBJ_Y + 1] = 148
    ram1[ADDR_OBJ_DIR + 1] = RAM_DIR_W
    ram1[ADDR_OBJ_HEALTH + 1] = 0x20  # 2 HP

    ram2 = ram1.copy()
    ram2[ADDR_OBJ_HEALTH + 1] = 0xF0  # 15 HP (hidden!)
    ram2[0x18:0x25] = np.arange(13, dtype=np.uint8) + 77  # LFSR RNG bytes (hidden!)

    obs1 = DirectEngineExtractor().extract(ram1, np.ones(4, dtype=bool), Intent.combat(), 2.0, True)
    obs2 = DirectEngineExtractor().extract(ram2, np.ones(4, dtype=bool), Intent.combat(), 2.0, True)
    for k in obs1:
        np.testing.assert_array_equal(obs1[k], obs2[k], err_msg=f"Hidden RAM leaked into {k}")


def test_invisible_bubble_curse_never_leaks_and_keeps_sword_unmasked() -> None:
    ram_clean = _blank_ram()
    ram_cursed = ram_clean.copy()
    ram_cursed[ADDR_SWORD_BLOCKED_LONG] = 160
    ram_cursed[ADDR_SWORD_BLOCKED] = 1

    obs_clean = DirectEngineExtractor().extract(ram_clean, np.ones(4, dtype=bool), Intent.combat(), 0.0, True)
    obs_cursed = DirectEngineExtractor().extract(ram_cursed, np.ones(4, dtype=bool), Intent.combat(), 0.0, True)

    for k in obs_clean:
        np.testing.assert_array_equal(obs_clean[k], obs_cursed[k], err_msg=f"Bubble curse leaked into {k}")
    assert bool(obs_cursed["allow_weapon"][WEAPON_SWORD_A]) is True

    # Privileged tracker DOES catch the Bubble touch for reward shaping
    tracker = PrivilegedTracker()
    tracker.on_reset(ram_clean)
    snap = tracker.on_step(ram_cursed, Intent.combat())
    assert snap.events[EVENT_NAMES.index("bubble_touched")] == 1.0


def test_intact_bomb_wall_is_indistinguishable_from_solid_wall() -> None:
    room = 0x53
    ram_wall = _blank_ram(level=1, room=room)
    ram_bomb = _blank_ram(level=1, room=room)
    # Set North door (top 3 bits of attr_a) to Wall vs Bomb
    ram_wall[PRG_ATTR_OFFSETS[0] + room] = DOOR_TYPE_WALL << 5
    ram_bomb[PRG_ATTR_OFFSETS[0] + room] = DOOR_TYPE_BOMB << 5
    # Mark wall border tiles unwalkable ($80)
    r0, r1, c0, c1 = DOOR_CELLS["N"]
    for c in range(c0, c1):
        for r in range(r0, r1):
            ram_wall[TILE_LAYOUT_OFFSET + c * 22 + r] = 0x80
            ram_bomb[TILE_LAYOUT_OFFSET + c * 22 + r] = 0x80

    grid_w, exits_w = extract_fair_grid_and_exits(ram_wall)
    grid_b, exits_b = extract_fair_grid_and_exits(ram_bomb)
    np.testing.assert_array_equal(grid_w, grid_b)
    np.testing.assert_array_equal(exits_w, exits_b)
    assert exits_b[0, 0] == 0.0  # North exit present == 0 while intact

    # Once bombed open (CurOpenedDoors N bit = 8), it becomes visibly open!
    ram_bomb[ADDR_CUR_OPENED_DOORS] = 8
    grid_open, exits_open = extract_fair_grid_and_exits(ram_bomb)
    assert exits_open[0, 0] == 1.0
    assert exits_open[0, 1] == 1.0
    assert exits_open[0, 4] == 1.0  # is_bombed_hole
    assert np.all(grid_open[r0:r1, c0:c1] == TILE_OPEN_DOOR)


def test_submerged_burrowed_offscreen_enemies_and_boulder_spawner_are_omitted() -> None:
    ram = _blank_ram(level=0, room=0x38)
    # Slot 1: submerged Zora (status=1 -> hidden)
    ram[ADDR_OBJ_ID + 1] = ENEMY_ZORA
    ram[ADDR_OBJ_STATUS + 1] = 1
    # Slot 2: burrowed Leever (status=0 -> hidden)
    ram[ADDR_OBJ_ID + 2] = ENEMY_RED_LEEVER
    ram[ADDR_OBJ_STATUS + 2] = 0
    # Slot 3: off-screen Wallmaster (status=0 -> hidden)
    ram[ADDR_OBJ_ID + 3] = ENEMY_WALLMASTER
    ram[ADDR_OBJ_STATUS + 3] = 0
    # Slot 4: dying Stalfos sparkle (metastate=0x11 -> omitted)
    ram[ADDR_OBJ_ID + 4] = ENEMY_STALFOS
    ram[ADDR_OBJ_METASTATE + 4] = 0x11
    # Slot 5: invisible Boulder spawner ($1F -> omitted from hostile)
    ram[ADDR_OBJ_ID + 5] = OBJ_BOULDER_SET
    # Slot 6: visible falling Boulder ($20 -> included in hostile)
    ram[ADDR_OBJ_ID + 6] = OBJ_BOULDER
    ram[ADDR_OBJ_X + 6] = 140
    ram[ADDR_OBJ_Y + 6] = 120

    obs = DirectEngineExtractor().extract(ram, np.ones(4, dtype=bool), Intent.combat(), 0.0, True)
    assert int(obs["enemy_mask"].sum()) == 0
    assert int(obs["hostile_mask"].sum()) == 1
    assert obs["hostile"][0, 0] == float(OBJ_BOULDER)

    # Surface the Zora (status=3) -> now visible!
    ram[ADDR_OBJ_STATUS + 1] = 3
    obs2 = DirectEngineExtractor().extract(ram, np.ones(4, dtype=bool), Intent.combat(), 0.0, True)
    assert int(obs2["enemy_mask"].sum()) == 1
    assert obs2["enemies"][0, 0] == float(ENEMY_ZORA)


def test_finite_difference_velocities_and_flank_geometry() -> None:
    ram = _blank_ram()
    ram[ADDR_OBJ_X] = 100
    ram[ADDR_OBJ_Y] = 148
    # Enemy directly East of Link at (132, 148) -> u_link_to_enemy = (+1, 0)
    ram[ADDR_OBJ_ID + 1] = 0x0B  # Red Darknut
    ram[ADDR_OBJ_X + 1] = 132
    ram[ADDR_OBJ_Y + 1] = 148

    ext = DirectEngineExtractor()

    # Case 1: facing West (toward Link) -> shielded front: flank_cos = -1.0, flank_sin = 0.0
    ram[ADDR_OBJ_DIR + 1] = RAM_DIR_W
    obs0 = ext.extract(ram, np.ones(4, dtype=bool), Intent.combat(), 0.0, fresh_room=True)
    assert obs0["link_hud"][2] == 0.0 and obs0["link_hud"][3] == 0.0
    assert obs0["enemies"][0, 6] == 0.0 and obs0["enemies"][0, 7] == 0.0
    assert pytest.approx(obs0["enemies"][0, 16], abs=1e-5) == -1.0
    assert pytest.approx(obs0["enemies"][0, 17], abs=1e-5) == 0.0

    # Case 2: next step (4 frames later), Link moves +4px E, Darknut moves -4px W and faces N (flank)
    ram[ADDR_OBJ_X] = 104
    ram[ADDR_OBJ_X + 1] = 128
    ram[ADDR_OBJ_DIR + 1] = RAM_DIR_N
    obs1 = ext.extract(ram, np.ones(4, dtype=bool), Intent.combat(), 4 / 60.0, fresh_room=False)
    assert pytest.approx(obs1["link_hud"][2], abs=1e-5) == 4.0 / 16.0
    # Relative dvx_4f = enemy_vx (-4) - link_vx (+4) = -8 -> -8/16 = -0.5
    assert pytest.approx(obs1["enemies"][0, 6], abs=1e-5) == -8.0 / 16.0
    assert pytest.approx(obs1["enemies"][0, 16], abs=1e-5) == 0.0  # clean side flank
    assert pytest.approx(obs1["enemies"][0, 17], abs=1e-5) == -1.0  # cross((1,0), (0,-1)) = -1

    # Case 3: Darknut faces East (away from Link) -> backstab: flank_cos = +1.0
    ram[ADDR_OBJ_DIR + 1] = RAM_DIR_E
    obs2 = ext.extract(ram, np.ones(4, dtype=bool), Intent.combat(), 8 / 60.0, fresh_room=False)
    assert pytest.approx(obs2["enemies"][0, 16], abs=1e-5) == 1.0


def test_zol_split_effective_hp_telescoping() -> None:
    ram = _blank_ram(level=3, room=0x7B)
    ram[ADDR_OBJ_ID + 1] = ENEMY_ZOL
    ram[ADDR_OBJ_HEALTH + 1] = 0x20  # 2 raw HP

    tracker = PrivilegedTracker()
    snap0 = tracker.on_reset(ram)
    assert snap0.probe[0] == 3.0  # unsplit Zol counted at 3.0!

    # Sword splits Zol into 2 Green Gels (1 HP each -> 2.0 effective HP -> +1.0 dmg dealt!)
    ram_split = ram.copy()
    ram_split[ADDR_OBJ_ID + 1] = ENEMY_GREEN_GEL
    ram_split[ADDR_OBJ_HEALTH + 1] = 0x10
    ram_split[ADDR_OBJ_ID + 2] = ENEMY_GREEN_GEL
    ram_split[ADDR_OBJ_HEALTH + 2] = 0x10
    snap1 = tracker.on_step(ram_split, Intent.combat())
    assert snap1.probe[0] == 2.0
    assert snap1.events[EVENT_NAMES.index("damage_dealt")] == 1.0

    # Kill both Gels -> 0.0 HP and room_cleared = 1.0
    ram_clear = ram_split.copy()
    ram_clear[ADDR_OBJ_ID + 1] = 0
    ram_clear[ADDR_OBJ_ID + 2] = 0
    snap2 = tracker.on_step(ram_clear, Intent.combat())
    assert snap2.probe[0] == 0.0
    assert snap2.events[EVENT_NAMES.index("damage_dealt")] == 2.0
    assert snap2.events[EVENT_NAMES.index("room_cleared")] == 1.0


def test_wasted_bomb_tracking_in_combat() -> None:
    ram = _blank_ram()
    ram[ADDR_OBJ_ID + 1] = ENEMY_STALFOS
    ram[ADDR_OBJ_HEALTH + 1] = 0x20
    ram[ADDR_INV_BOMBS] = 4

    tracker = PrivilegedTracker()
    tracker.on_reset(ram)

    ram_blast = ram.copy()
    ram_blast[ADDR_INV_BOMBS] = 3
    ram_blast[ADDR_BOMB1_ANIM] = 19  # exploding
    s1 = tracker.on_step(ram_blast, Intent.combat())
    assert s1.events[EVENT_NAMES.index("bombs_used")] == 1.0
    assert s1.events[EVENT_NAMES.index("bombs_wasted")] == 0.0

    ram_done = ram_blast.copy()
    ram_done[ADDR_BOMB1_ANIM] = 0  # blast finished, 0 damage dealt
    s2 = tracker.on_step(ram_done, Intent.combat())
    assert s2.events[EVENT_NAMES.index("bombs_wasted")] == 1.0


def test_cave_exit_hysteresis_and_hud_compass_fairness() -> None:
    ram = _blank_ram(level=1, room=0x73)
    ram[PRG_TRIFORCE_ROOM] = 0x36
    ram[ADDR_LINK_GRID_OFFSET] = 3  # off-grid right below cave mouth

    obs_no_compass = DirectEngineExtractor().extract(
        ram, np.ones(4, dtype=bool), Intent.combat(), 0.0, True, just_exited_cave=True
    )
    # Cave exit off-grid masks everything except IDLE and S
    assert list(obs_no_compass["allow_move"]) == [True, False, True, False, False]
    # Without compass, triforce coords MUST be (-1, -1)
    assert list(obs_no_compass["hud_map"]) == [0, 3, 7, -1, -1, 0, 0]

    # With compass for Level 1 (bit 0 of $667), triforce dot becomes visible on HUD
    ram[ADDR_INV_COMPASS] = 0x01
    obs_compass = DirectEngineExtractor().extract(
        ram, np.ones(4, dtype=bool), Intent.combat(), 0.0, True, just_exited_cave=False
    )
    assert list(obs_compass["hud_map"]) == [0, 3, 7, 6, 3, 0, 1]


def test_submenu_ring_navigation_matches_nes_rules() -> None:
    ram = _blank_ram()
    ram[ADDR_INV_WOOD_BOOMERANG] = 1  # slot 0
    ram[ADDR_INV_BOMBS] = 4           # slot 1
    ram[ADDR_INV_ARROWS] = 1          # slot 2 (requires bow!)
    ram[ADDR_INV_BOW] = 0
    # Without bow, slot 2 is skipped: 0 -> 1 -> 0
    assert submenu_search(ram, 0, SEARCH_RIGHT) == 1
    assert submenu_search(ram, 1, SEARCH_RIGHT) == 0
    assert submenu_way(ram, 0, 2) is None

    # With bow, ring is 0 <-> 1 <-> 2
    ram[ADDR_INV_BOW] = 1
    assert submenu_search(ram, 1, SEARCH_RIGHT) == 2
    assert submenu_way(ram, 0, 2) == (SEARCH_LEFT, 1)
    assert submenu_way(ram, 2, 1) == (SEARCH_LEFT, 1)


def test_geodesic_goal_grid_routes_around_walls_and_respects_exit_span() -> None:
    grid = np.full((22, 32), TILE_WALKABLE, dtype=np.uint8)
    # Build a vertical wall splitting the room except for a gap at row 2
    grid[3:, 16] = TILE_WALL

    # COMBAT returns all zeros
    g_combat = compute_goal_grid(grid, Intent.combat())
    assert float(g_combat.max()) == 0.0

    # GOTO_POINT on right side (col 20, row 10) -> left side must decay around the row-2 gap
    g_goto = compute_goal_grid(grid, Intent.goto_point(20 * 8 + 4, 56 + 10 * 8 + 4))
    assert g_goto[10, 20] == pytest.approx(1.0)
    assert g_goto[10, 16] == 0.0  # impassable wall cell
    assert g_goto[2, 15] > g_goto[10, 15] > 0.0  # gap at row 2 is strictly closer geodesically!

    # EXIT_EDGE West upper span (rows 2..5) seeds upper span, not lower rows
    g_exit = compute_goal_grid(grid, Intent.exit_edge("W", span=(2, 5)))
    assert g_exit[3, 0] == pytest.approx(1.0)
    assert g_exit[18, 0] < g_exit[3, 0]


def test_goal0_bucket_discovery_and_beam_deprived_loadout() -> None:
    for bname, (_, entries) in GOAL0_BUCKETS.items():
        found = sum(len(discover_states_for_prefix(prefix)) for prefix, _ in entries)
        assert found > 0, f"No .state files found for bucket {bname}"

    rng = np.random.default_rng(12345)
    sub_full = 0
    n = 1000
    for _ in range(n):
        hp, containers, ov, intent = sample_goal0_loadout(rng, state_name="1_53s_0")
        assert 1 <= hp <= 2 * containers
        assert ov["sword"] == 1
        assert not (intent.allow_b_item and intent.allow_bombs)
        if hp < 2 * containers:
            sub_full += 1
    # Target is 75% sub-full HP
    assert 0.70 <= (sub_full / n) <= 0.80

    # Level 3 states receive realistic White Sword + 5-6 containers
    hp3, c3, ov3, _ = sample_goal0_loadout(rng, state_name="3_5bs_0")
    assert ov3["sword"] == 2 and c3 in (5, 6) and 1 <= hp3 <= 2 * c3

    task = Goal0CombatTask()
    sc = task.scenario(rng, 0, 0)
    assert sc.state is not None


def test_cortex_weapon_authorization_and_equipped_only_masking() -> None:
    ram = _blank_ram()
    ram[ADDR_INV_WOOD_BOOMERANG] = 1
    ram[ADDR_INV_BOMBS] = 4
    ram[ADDR_SELECTED_ITEM] = 0  # Boomerang equipped

    ext = DirectEngineExtractor()
    # Boomerang equipped & allowed, bombs disallowed -> only Boomerang (+Sword/None) unmasked
    obs_boom = ext.extract(
        ram, np.ones(4, dtype=bool), Intent.combat(allow_b_item=True, allow_bombs=False), 0.0, True
    )
    assert bool(obs_boom["allow_weapon"][WEAPON_BOOMERANG_B]) is True
    assert bool(obs_boom["allow_weapon"][WEAPON_BOMB_B]) is False

    # Cortex disables B-items -> Boomerang masked out
    obs_no_b = ext.extract(
        ram, np.ones(4, dtype=bool), Intent.combat(allow_b_item=False, allow_bombs=False), 0.0, False
    )
    assert bool(obs_no_b["allow_weapon"][WEAPON_BOOMERANG_B]) is False
    assert bool(obs_no_b["allow_weapon"][WEAPON_BOMB_B]) is False

    # Switch equipped slot to Bombs ($656 = 1), combat bombs still False -> Bomb masked out
    ram[ADDR_SELECTED_ITEM] = 1
    obs_bomb_blocked = ext.extract(
        ram, np.ones(4, dtype=bool), Intent.combat(allow_b_item=True, allow_bombs=False), 0.0, False
    )
    assert bool(obs_bomb_blocked["allow_weapon"][WEAPON_BOMB_B]) is False
    assert bool(obs_bomb_blocked["allow_weapon"][WEAPON_BOOMERANG_B]) is False

    # Cortex authorizes combat bombs (or BOMB_POINT) -> Bomb unmasked, Boomerang remains masked
    obs_bomb_ok = ext.extract(
        ram, np.ones(4, dtype=bool), Intent.combat(allow_b_item=False, allow_bombs=True), 0.0, False
    )
    assert bool(obs_bomb_ok["allow_weapon"][WEAPON_BOMB_B]) is True
    assert bool(obs_bomb_ok["allow_weapon"][WEAPON_BOOMERANG_B]) is False

    obs_bomb_pt = ext.extract(ram, np.ones(4, dtype=bool), Intent.bomb_point(128.0, 96.0), 0.0, False)
    assert bool(obs_bomb_pt["allow_weapon"][WEAPON_BOMB_B]) is True


def test_sword_whiff_tracking_penalizes_empty_air_swings_only() -> None:
    ram = _blank_ram()
    ram[ADDR_OBJ_ID + 1] = ENEMY_STALFOS
    ram[ADDR_OBJ_HEALTH + 1] = 0x20

    tracker = PrivilegedTracker()
    tracker.on_reset(ram)

    # Whiff: sword swings, finishes with 0 damage dealt -> sword_whiffs = 1.0
    ram_swing = ram.copy()
    ram_swing[ADDR_SWORD_ANIM] = 1
    s1 = tracker.on_step(ram_swing, Intent.combat(), sword_active_4f=True)
    assert s1.events[EVENT_NAMES.index("sword_whiffs")] == 0.0
    s2 = tracker.on_step(ram, Intent.combat(), sword_active_4f=False)
    assert s2.events[EVENT_NAMES.index("sword_whiffs")] == 1.0

    # Hit: sword swings, deals 1.0 damage, finishes -> sword_whiffs = 0.0
    ram_hit = ram_swing.copy()
    ram_hit[ADDR_OBJ_HEALTH + 1] = 0x10
    tracker.on_step(ram_hit, Intent.combat(), sword_active_4f=True)
    ram_after = ram.copy()
    ram_after[ADDR_OBJ_HEALTH + 1] = 0x10
    s4 = tracker.on_step(ram_after, Intent.combat(), sword_active_4f=False)
    assert s4.events[EVENT_NAMES.index("sword_whiffs")] == 0.0


def test_masked_baseline_policies_respect_action_masks() -> None:
    obs = {
        "allow_move": np.array([[True, False, True, False, False], [True, True, False, False, True]]),
        "allow_weapon": np.array([[True, False, False, True, False, False], [True, True, False, False, False, False]]),
    }
    for spec in ("null", "uniform", "sticky:4"):
        pol = make_baseline(spec)
        pol.reset(2, seed=7)
        for _ in range(25):
            act = pol.act(obs)
            assert act.shape == (2, 2)
            for i in range(2):
                assert obs["allow_move"][i, act[i, 0]]
                assert obs["allow_weapon"][i, act[i, 1]]


def test_push_block_goal_grid_seeds_opposite_approach_face() -> None:
    from loz_harness.constants import GAMEPLAY_START_Y, TILE_BLOCK

    grid = np.full((22, 32), TILE_WALKABLE, dtype=np.uint8)
    # Place a 2x2 interior block at rows 10..11, cols 12..13 (matching Level 1 room 1:0x22 west block)
    grid[10:12, 12:14] = TILE_BLOCK
    bx = float(13 * 8)                 # 104 px (inside cols 12..13)
    by = float(GAMEPLAY_START_Y + 11 * 8)  # 144 px (inside rows 10..11)

    # Pushing N must seed South face (row 12, cols 12..13) == 1.0, NOT North face (row 9) or East face (col 14)
    gg_n = compute_goal_grid(grid, Intent.push_block(bx, by, "N"))
    assert gg_n[12, 12] == pytest.approx(1.0)
    assert gg_n[12, 13] == pytest.approx(1.0)
    assert gg_n[9, 12] < gg_n[12, 12]
    assert gg_n[10, 14] < gg_n[12, 12]
    assert gg_n[10, 12] == 0.0  # impassable block interior is not seeded

    # Pushing S must seed North face (row 9, cols 12..13) == 1.0
    gg_s = compute_goal_grid(grid, Intent.push_block(bx, by, "S"))
    assert gg_s[9, 12] == pytest.approx(1.0)
    assert gg_s[9, 13] == pytest.approx(1.0)
    assert gg_s[12, 12] < gg_s[9, 12]

    # Pushing E must seed West face (rows 10..11, col 11) == 1.0
    gg_e = compute_goal_grid(grid, Intent.push_block(bx, by, "E"))
    assert gg_e[10, 11] == pytest.approx(1.0)
    assert gg_e[11, 11] == pytest.approx(1.0)
    assert gg_e[10, 14] < gg_e[10, 11]

    # Pushing W must seed East face (rows 10..11, col 14) == 1.0
    gg_w = compute_goal_grid(grid, Intent.push_block(bx, by, "W"))
    assert gg_w[10, 14] == pytest.approx(1.0)
    assert gg_w[11, 14] == pytest.approx(1.0)
    assert gg_w[10, 11] < gg_w[10, 14]
