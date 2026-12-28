"""Vision-parity Direct Engine extractor (zobs_v1) and Privileged Training/Eval Probe.

STRICT FAIRNESS CONTRACT (zelda1_brainstorm_and_harness.md §3.3):
- Zero analytical trajectory/collision forecasts (no entity_contact, entity_threat, wizzrobe_lane).
- Zero Watch RNG/timer beliefs (no entity_shooter heat, entity_chase).
- Zero room_id embeddings, hidden enemy HP, or invisible Bubble sword-curse timers ($4C/$52E).
- Velocities are strictly 4-frame finite differences `(x_t - x_{t-4}) / 4.0` (exact 0 on fresh room).
- Submerged Zoras, burrowed Leevers, off-screen Wallmasters, invisible boulder spawners, and
  intact uncracked bombable walls are completely omitted / indistinguishable from solid walls.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import gymnasium as gym
import numpy as np

from .constants import (
    ADDR_ARROW_ANIM,
    ADDR_BEAM_ANIM,
    ADDR_BOMB1_ANIM,
    ADDR_BOMB2_ANIM,
    ADDR_BOOMERANG_ANIM,
    ADDR_CAVE_FLAGS,
    ADDR_CAVE_ITEM_IDS,
    ADDR_CAVE_PRICES,
    ADDR_DODONGO_BOMB_HITS,
    ADDR_HAS_USED_CANDLE,
    ADDR_HEARTS_AND_CONTAINERS,
    ADDR_INV_ARROWS,
    ADDR_INV_BOMBS,
    ADDR_INV_BOW,
    ADDR_INV_CANDLE,
    ADDR_INV_COMPASS,
    ADDR_INV_COMPASS9,
    ADDR_INV_KEYS,
    ADDR_INV_LADDER,
    ADDR_INV_MAGIC_BOOMERANG,
    ADDR_INV_MAGIC_KEY,
    ADDR_INV_MAGIC_SHIELD,
    ADDR_INV_MAP,
    ADDR_INV_MAP9,
    ADDR_INV_RING,
    ADDR_INV_RUPEES,
    ADDR_INV_SWORD,
    ADDR_INV_TRIFORCE,
    ADDR_INV_WOOD_BOOMERANG,
    ADDR_LEVEL,
    ADDR_LINK_GRID_OFFSET,
    ADDR_LINK_PARALYZED,
    ADDR_LINK_SHOVE_DIR,
    ADDR_MODE,
    ADDR_OBJ_DIR,
    ADDR_OBJ_HEALTH,
    ADDR_OBJ_ID,
    ADDR_OBJ_INVINCIBILITY,
    ADDR_OBJ_METASTATE,
    ADDR_OBJ_STATUS,
    ADDR_OBJ_STUN_TIMER,
    ADDR_OBJ_X,
    ADDR_OBJ_Y,
    ADDR_PARTIAL_HEARTS,
    ADDR_ROOM_ID,
    ADDR_SELECTED_ITEM,
    ADDR_SWORD_ANIM,
    ADDR_SWORD_BLOCKED,
    ADDR_SWORD_BLOCKED_LONG,
    ADDR_TREASURE_FLAG,
    ADDR_TREASURE_X,
    ADDR_TREASURE_Y,
    B_SLOT_TO_INDEX,
    ENEMY_DODONGO,
    ENEMY_DODONGO2,
    ENEMY_FEATURES,
    ENEMY_MANHANDLA,
    ENEMY_ZOL,
    ENEMY_ZORA,
    EXIT_FEATURES,
    EXIT_SLOTS,
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    HOSTILE_FEATURES,
    HUD_MAP_DIM,
    INTENT_DIM,
    ITEM_CARRIER_TYPES,
    LINK_HUD_DIM,
    MAX_ENEMIES,
    MAX_HOSTILE,
    MAX_PICKUPS,
    MAX_WEAPONS,
    MODE_CAVE,
    MODE_CELLAR,
    MODE_DYING,
    MODE_GAME_OVER,
    MODE_SHORTCUT_CAVE,
    MOVE_IDLE,
    MOVE_N,
    MOVE_S,
    NUM_TILE_CLASSES,
    OBJ_BOULDER_SET,
    OBJ_DROPPED_ITEM,
    OBJ_GUARD_FIRE,
    PICKUP_FEATURES,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    PRG_TRIFORCE_ROOM,
    RAM_DIR_TO_INDEX,
    RAM_DIR_UNIT_VEC,
    SLOT_ARROW,
    SLOT_BEAM,
    SLOT_BOMB_1,
    SLOT_BOMB_2,
    SLOT_BOOMERANG,
    SPRITE_PICKUP_OFFSET,
    SPRITE_WPN_ARROW,
    SPRITE_WPN_BOMB,
    SPRITE_WPN_BOMB_BLAST,
    SPRITE_WPN_BOOMERANG,
    SPRITE_WPN_CANDLE_FLAME,
    SPRITE_WPN_MAGIC,
    SPRITE_WPN_SWORD_BEAM,
    WEAPON_ARROW_B,
    WEAPON_BOMB_B,
    WEAPON_BOOMERANG_B,
    WEAPON_CANDLE_B,
    WEAPON_FEATURES,
    WEAPON_NONE,
    WEAPON_SWORD_A,
    is_enemy_visible,
    is_hazard_id,
    is_monster_id,
    is_shot_id,
)
from .grid import compute_goal_grid, extract_fair_grid_and_exits
from .intent import Intent, IntentMode, encode_intent_vec

CAVE_WARE_XS = (0x58, 0x78, 0x98)
CAVE_WARE_Y = 0x98
ITEM_NONE_CAVE = 0x3F
NUM_ITEM_IDS = 0x24

EVENT_NAMES = (
    "damage_dealt",
    "damage_taken",
    "health_gained",
    "kills",
    "bubble_touched",
    "bombs_used",
    "bombs_wasted",
    "shield_blocks",
    "triforce_gained",
    "room_cleared",
    "exited_room",
    "sword_gained",
    "keys_gained",
    "sword_whiffs",
)

PROBE_NAMES = (
    "effective_enemy_hp",
    "initial_effective_hp",
    "living_enemies",
    "health_half",
    "max_health_half",
    "sword_tier",
    "bombs",
    "keys",
    "rupees",
    "triforce_pieces",
    "level",
    "location",
    "in_cave",
    "sword_blocked",
    "link_x",
    "link_y",
    "goal_val",
    "nav_mode",
)


def decode_hearts_half(ram: np.ndarray) -> tuple[int, int]:
    """Decode ``(hp_half, max_hp_half)`` from ``$66F`` and ``$670`` matching ``GameView::health``."""
    hc = int(ram[ADDR_HEARTS_AND_CONTAINERS])
    containers = ((hc >> 4) & 0x0F) + 1
    filled = hc & 0x0F
    partial_byte = int(ram[ADDR_PARTIAL_HEARTS])
    partial_half = 2 if partial_byte >= 0x80 else (1 if partial_byte > 0 else 0)
    if filled >= containers:
        filled = containers
        partial_half = 0
    hp_half = min(2 * containers, 2 * filled + partial_half)
    return hp_half, 2 * containers


def zobs_v1_gym_space() -> gym.spaces.Dict:
    """Gymnasium observation space matching ``ZeldaObsV1`` (single environment)."""
    return gym.spaces.Dict({
        "link_hud": gym.spaces.Box(-np.inf, np.inf, shape=(LINK_HUD_DIM,), dtype=np.float32),
        "exits": gym.spaces.Box(-np.inf, np.inf, shape=(EXIT_SLOTS, EXIT_FEATURES), dtype=np.float32),
        "grid": gym.spaces.Box(0, NUM_TILE_CLASSES - 1, shape=(GRID_ROWS, GRID_COLS), dtype=np.uint8),
        "intent_vec": gym.spaces.Box(-np.inf, np.inf, shape=(INTENT_DIM,), dtype=np.float32),
        "goal_grid": gym.spaces.Box(0.0, 1.0, shape=(GRID_ROWS, GRID_COLS), dtype=np.float32),
        "enemies": gym.spaces.Box(-np.inf, np.inf, shape=(MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32),
        "enemy_mask": gym.spaces.Box(0, 1, shape=(MAX_ENEMIES,), dtype=np.bool_),
        "hostile": gym.spaces.Box(-np.inf, np.inf, shape=(MAX_HOSTILE, HOSTILE_FEATURES), dtype=np.float32),
        "hostile_mask": gym.spaces.Box(0, 1, shape=(MAX_HOSTILE,), dtype=np.bool_),
        "weapons": gym.spaces.Box(-np.inf, np.inf, shape=(MAX_WEAPONS, WEAPON_FEATURES), dtype=np.float32),
        "weapon_mask": gym.spaces.Box(0, 1, shape=(MAX_WEAPONS,), dtype=np.bool_),
        "pickups": gym.spaces.Box(-np.inf, np.inf, shape=(MAX_PICKUPS, PICKUP_FEATURES), dtype=np.float32),
        "pickup_mask": gym.spaces.Box(0, 1, shape=(MAX_PICKUPS,), dtype=np.bool_),
        "allow_move": gym.spaces.Box(0, 1, shape=(5,), dtype=np.bool_),
        "allow_weapon": gym.spaces.Box(0, 1, shape=(6,), dtype=np.bool_),
        "hud_map": gym.spaces.Box(-1, 255, shape=(HUD_MAP_DIM,), dtype=np.int16),
    })


def _ego_geometry(
    ex: float,
    ey: float,
    evx_4f: float,
    evy_4f: float,
    px: float,
    py: float,
    lvx_4f: float,
    lvy_4f: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    dx = ex - px
    dy = ey - py
    dist = math.hypot(dx, dy)
    if dist > 1e-5:
        ux = dx / dist
        uy = dy / dist
    else:
        ux = 0.0
        uy = 0.0
    dvx = evx_4f - lvx_4f
    dvy = evy_4f - lvy_4f
    align_x = 1.0 - min(abs(dx) / 16.0, 1.0)
    align_y = 1.0 - min(abs(dy) / 16.0, 1.0)
    return (
        dx / 256.0,
        dy / 256.0,
        dist / 256.0,
        ux,
        uy,
        dvx / 16.0,
        dvy / 16.0,
        align_x,
        align_y,
        ex / 256.0,
        (ey - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT),
    )


def compute_fair_action_masks(
    ram: np.ndarray,
    move_mask_4: np.ndarray,
    just_exited_cave: bool = False,
    intent: Intent | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly fair ``(allow_move[5], allow_weapon[6])`` masks.

    - ``allow_weapon[SWORD_A]`` deliberately stays UNMASKED during an invisible Bubble curse
      (``$4C`` / ``$52E``) to maintain 100% plug-and-play Vision parity.
    - B-item slots are strictly gated to the **currently equipped NES B-item** (``$656``) AND
      Cortex authorization flags (``intent.allow_b_item`` / ``intent.allow_bombs`` /
      ``IntentMode.BOMB_POINT``). The Cerebellum never presses ``START`` to swap inventory.
    """
    allow_move = np.zeros(5, dtype=np.bool_)
    allow_move[MOVE_IDLE] = True
    allow_move[1:5] = np.asarray(move_mask_4, dtype=np.bool_)[:4]

    if just_exited_cave:
        allow_move[MOVE_N] = False
        grid_offset = int(ram[ADDR_LINK_GRID_OFFSET])
        if grid_offset != 0:
            # Off-grid immediately below cave mouth: only IDLE or S is safe
            allow_move[1:5] = False
            allow_move[MOVE_S] = True

    link_status = int(ram[ADDR_OBJ_STATUS])
    shove_dir = int(ram[ADDR_LINK_SHOVE_DIR])
    paralyzed = int(ram[ADDR_LINK_PARALYZED])
    link_can_act = (link_status in (0, 0x31)) and (shove_dir == 0) and (paralyzed == 0)

    sword_tier = int(ram[ADDR_INV_SWORD])
    bombs = int(ram[ADDR_INV_BOMBS])
    has_boomerang = (int(ram[ADDR_INV_WOOD_BOOMERANG]) != 0) or (int(ram[ADDR_INV_MAGIC_BOOMERANG]) != 0)
    has_bow = int(ram[ADDR_INV_BOW]) != 0
    has_arrows = int(ram[ADDR_INV_ARROWS]) != 0
    rupees = int(ram[ADDR_INV_RUPEES])
    candle_tier = int(ram[ADDR_INV_CANDLE])

    s10 = int(ram[ADDR_BOMB1_ANIM])
    s11 = int(ram[ADDR_BOMB2_ANIM])
    usable_bomb = lambda s: (s == 0) or ((s & 0xF0) != 0x10)
    if usable_bomb(s10):
        bomb_slot_ok = (s11 == 0) or (s11 >= 0x13)
    elif usable_bomb(s11):
        bomb_slot_ok = (s10 == 0) or (s10 >= 0x13)
    else:
        bomb_slot_ok = False

    boom_anim = int(ram[ADDR_BOOMERANG_ANIM])
    arrow_anim = int(ram[ADDR_ARROW_ANIM])
    sel_slot = int(ram[ADDR_SELECTED_ITEM])

    active_intent = intent if intent is not None else Intent.combat()
    bombs_authorized = (active_intent.mode == IntentMode.BOMB_POINT) or bool(active_intent.allow_bombs)
    b_item_authorized = bool(active_intent.allow_b_item)

    allow_weapon = np.zeros(6, dtype=np.bool_)
    allow_weapon[WEAPON_NONE] = True
    # Note: intentionally ignores $4C / $52E (invisible Bubble curse) for Vision parity!
    allow_weapon[WEAPON_SWORD_A] = (
        link_can_act and (sword_tier > 0) and (int(ram[ADDR_SWORD_ANIM]) == 0)
    )
    allow_weapon[WEAPON_BOMB_B] = (
        (sel_slot == 1) and bombs_authorized and link_can_act and (bombs > 0) and bomb_slot_ok
    )
    allow_weapon[WEAPON_BOOMERANG_B] = (
        (sel_slot == 0)
        and b_item_authorized
        and link_can_act
        and has_boomerang
        and ((boom_anim == 0) or ((boom_anim & 0x80) != 0))
    )
    allow_weapon[WEAPON_ARROW_B] = (
        (sel_slot == 2)
        and b_item_authorized
        and link_can_act
        and has_bow
        and has_arrows
        and (rupees > 0)
        and ((arrow_anim == 0) or ((arrow_anim & 0x80) != 0))
    )
    allow_weapon[WEAPON_CANDLE_B] = (
        (sel_slot == 4)
        and b_item_authorized
        and link_can_act
        and (candle_tier > 0)
        and ((s10 == 0) or (s11 == 0))
        and (candle_tier >= 2 or int(ram[ADDR_HAS_USED_CANDLE]) == 0)
    )
    return allow_move, allow_weapon


class DirectEngineExtractor:
    """Zero-noise oracle extractor from NES RAM -> ``zobs_v1`` (100% Vision parity)."""

    def __init__(
        self,
        vision_jitter_px: float = 0.0,
        vision_drop_prob: float = 0.0,
    ) -> None:
        self.vision_jitter_px = float(vision_jitter_px)
        self.vision_drop_prob = float(vision_drop_prob)
        self._prev_link_xy: tuple[float, float] | None = None
        self._prev_obj_xy: dict[int, tuple[int, float, float]] = {}
        self._prev_wpn_xy: dict[int, tuple[int, float, float]] = {}
        self._prev_pickup_xy: dict[tuple[str, int], tuple[int, float, float]] = {}

    def reset(self) -> None:
        self._prev_link_xy = None
        self._prev_obj_xy.clear()
        self._prev_wpn_xy.clear()
        self._prev_pickup_xy.clear()

    def _jitter(self, x: float, y: float, rng: np.random.Generator | None) -> tuple[float, float]:
        if self.vision_jitter_px > 0.0 and rng is not None:
            jx = float(rng.uniform(-self.vision_jitter_px, self.vision_jitter_px))
            jy = float(rng.uniform(-self.vision_jitter_px, self.vision_jitter_px))
            return x + jx, y + jy
        return x, y

    def extract(
        self,
        ram: np.ndarray,
        move_mask_4: np.ndarray,
        intent: Intent,
        room_elapsed_s: float,
        fresh_room: bool,
        just_exited_cave: bool = False,
        flashing_slots_4f: set[int] | None = None,
        link_flashing_4f: bool = False,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        if fresh_room:
            self.reset()

        flashing_slots = flashing_slots_4f or set()

        # 1. Link kinematics (4-frame finite difference; exact 0 on fresh_room)
        raw_px = float(ram[ADDR_OBJ_X])
        raw_py = float(ram[ADDR_OBJ_Y])
        px, py = self._jitter(raw_px, raw_py, rng)
        if fresh_room or self._prev_link_xy is None:
            lvx_4f, lvy_4f = 0.0, 0.0
        else:
            lvx_4f = px - self._prev_link_xy[0]
            lvy_4f = py - self._prev_link_xy[1]
        self._prev_link_xy = (px, py)

        # Link visual pose, facing, HUD counters, loadout
        link_hud = np.zeros(LINK_HUD_DIM, dtype=np.float32)
        link_hud[0] = px / 256.0
        link_hud[1] = (py - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT)
        link_hud[2] = lvx_4f / 16.0
        link_hud[3] = lvy_4f / 16.0
        link_hud[4] = 1.0 if fresh_room else 0.0

        # Facing one-hot [5:9] (N, S, W, E)
        link_dir = int(ram[ADDR_OBJ_DIR])
        dir_idx = RAM_DIR_TO_INDEX.get(link_dir)
        if dir_idx is not None:
            link_hud[5 + dir_idx] = 1.0

        # Pose one-hot [9:14] (normal, sword_swing, item_use, knocked_back, paralyzed)
        if int(ram[ADDR_LINK_PARALYZED]) != 0:
            link_hud[13] = 1.0
        elif int(ram[ADDR_LINK_SHOVE_DIR]) != 0:
            link_hud[12] = 1.0
        elif int(ram[ADDR_SWORD_ANIM]) != 0:
            link_hud[10] = 1.0
        elif (int(ram[ADDR_OBJ_STATUS]) & 0xF0) in (0x10, 0x20, 0x30):
            link_hud[11] = 1.0
        else:
            link_hud[9] = 1.0

        # Link flashing over the 4-frame window [14]
        is_link_flashing = link_flashing_4f or (int(ram[ADDR_OBJ_INVINCIBILITY]) > 0)
        link_hud[14] = 1.0 if is_link_flashing else 0.0

        # Visible HUD counters & bars [15:22]
        hp_half, max_hp_half = decode_hearts_half(ram)
        sword_tier = min(3, int(ram[ADDR_INV_SWORD]))
        has_full_hp_beams = (sword_tier > 0) and (hp_half == max_hp_half)
        shown_rupees = int(ram[ADDR_INV_RUPEES])
        keys = int(ram[ADDR_INV_KEYS])
        has_magic_key = int(ram[ADDR_INV_MAGIC_KEY]) != 0
        bombs = int(ram[ADDR_INV_BOMBS])
        selected_slot = int(ram[ADDR_SELECTED_ITEM])

        link_hud[15] = hp_half / 32.0
        link_hud[16] = max_hp_half / 32.0
        link_hud[17] = 1.0 if has_full_hp_beams else 0.0
        link_hud[18] = shown_rupees / 255.0
        link_hud[19] = 1.0 if has_magic_key else min(keys, 16) / 16.0
        link_hud[20] = min(bombs, 16) / 16.0
        link_hud[21] = float(B_SLOT_TO_INDEX.get(selected_slot, 0)) / 8.0

        # Visible / latched loadout [22:38] (16 floats)
        # sword_tier_oh(4) [22:26]
        link_hud[22 + sword_tier] = 1.0
        # magic_shield(1) [26]
        link_hud[26] = 1.0 if int(ram[ADDR_INV_MAGIC_SHIELD]) != 0 else 0.0
        # ring_tier_oh(3: green/blue/red from tunic color) [27:30]
        ring_tier = min(2, int(ram[ADDR_INV_RING]))
        link_hud[27 + ring_tier] = 1.0
        # boomerang_tier_oh(3: none/wood/magic) [30:33]
        if int(ram[ADDR_INV_MAGIC_BOOMERANG]) != 0:
            boom_tier = 2
        elif int(ram[ADDR_INV_WOOD_BOOMERANG]) != 0:
            boom_tier = 1
        else:
            boom_tier = 0
        link_hud[30 + boom_tier] = 1.0
        # has_bow_and_arrows(1) [33]
        link_hud[33] = 1.0 if (int(ram[ADDR_INV_BOW]) != 0 and int(ram[ADDR_INV_ARROWS]) != 0) else 0.0
        # candle_tier_oh(3: none/blue/red) [34:37]
        candle_tier = min(2, int(ram[ADDR_INV_CANDLE]))
        link_hud[34 + candle_tier] = 1.0
        # has_ladder(1) [37]
        has_ladder = int(ram[ADDR_INV_LADDER]) != 0
        link_hud[37] = 1.0 if has_ladder else 0.0

        # Fair room-relative clock [38]
        link_hud[38] = float(room_elapsed_s) / 60.0

        # 2. Fair playfield grid & exits (no uncracked bomb walls!)
        grid, exits = extract_fair_grid_and_exits(ram)

        # 3. Grounded Intent vector & fair Dijkstra geodesic goal_grid
        intent_vec = encode_intent_vec(intent, px, py)
        goal_grid = compute_goal_grid(
            grid,
            intent,
            has_ladder=has_ladder,
            has_key=(keys > 0 or has_magic_key),
        )

        # 4. Masked Ego-Centric Entity Pools (nearest-first, strictly visual!)
        mode = int(ram[ADDR_MODE])
        level = int(ram[ADDR_LEVEL])
        in_cave = mode in (MODE_CAVE, MODE_SHORTCUT_CAVE)
        treasure_visible = (not in_cave) and (int(ram[ADDR_TREASURE_FLAG]) == 0)
        treasure_x = float(ram[ADDR_TREASURE_X])
        treasure_y = float(ram[ADDR_TREASURE_Y])

        enemy_rows: list[tuple[float, np.ndarray]] = []
        hostile_rows: list[tuple[float, np.ndarray]] = []
        pickup_rows: list[tuple[float, np.ndarray]] = []
        next_obj_xy: dict[int, tuple[int, float, float]] = {}
        next_pickup_xy: dict[tuple[str, int], tuple[int, float, float]] = {}

        for slot in range(1, 0x0C):
            obj_id = int(ram[ADDR_OBJ_ID + slot])
            if obj_id == 0:
                continue
            spawn_state = int(ram[ADDR_OBJ_METASTATE + slot])
            status = int(ram[ADDR_OBJ_STATUS + slot])
            raw_ex = float(ram[ADDR_OBJ_X + slot])
            raw_ey = float(ram[ADDR_OBJ_Y + slot])

            if is_monster_id(obj_id):
                if obj_id == OBJ_GUARD_FIRE:
                    # Standing guard fires beside dungeon old men hurt on touch -> treat as hostile hazard
                    pass
                else:
                    if not is_enemy_visible(obj_id, spawn_state, status):
                        continue
                    if self.vision_drop_prob > 0.0 and rng is not None and rng.random() < self.vision_drop_prob:
                        continue
                    ex, ey = self._jitter(raw_ex, raw_ey, rng)
                    prev = self._prev_obj_xy.get(slot)
                    if prev is not None and prev[0] == obj_id:
                        evx_4f = ex - prev[1]
                        evy_4f = ey - prev[2]
                    else:
                        evx_4f, evy_4f = 0.0, 0.0
                    next_obj_xy[slot] = (obj_id, ex, ey)

                    ego = _ego_geometry(ex, ey, evx_4f, evy_4f, px, py, lvx_4f, lvy_4f)
                    dist_norm = ego[2]
                    ux, uy = ego[3], ego[4]

                    row = np.zeros(ENEMY_FEATURES, dtype=np.float32)
                    row[0] = float(obj_id)
                    row[1:12] = ego

                    e_dir = int(ram[ADDR_OBJ_DIR + slot])
                    ed_idx = RAM_DIR_TO_INDEX.get(e_dir)
                    if ed_idx is not None:
                        row[12 + ed_idx] = 1.0
                        fx, fy = RAM_DIR_UNIT_VEC[e_dir]
                        # flank_cos = dot(u_link_to_enemy, enemy_facing): -1 shielded front, 0 flank, +1 backstab
                        row[16] = ux * fx + uy * fy
                        row[17] = ux * fy - uy * fx

                    e_flash = (slot in flashing_slots) or (int(ram[ADDR_OBJ_INVINCIBILITY + slot]) > 0)
                    row[18] = 1.0 if e_flash else 0.0
                    row[19] = 1.0 if (1 <= spawn_state <= 4) else 0.0
                    carries_item = (
                        treasure_visible
                        and slot == 1
                        and (obj_id in ITEM_CARRIER_TYPES)
                        and abs(treasure_x - raw_ex) <= 12.0
                        and abs(treasure_y - raw_ey) <= 12.0
                    )
                    row[20] = 1.0 if carries_item else 0.0
                    enemy_rows.append((dist_norm, row))
                    continue

            if is_shot_id(obj_id) or (is_hazard_id(obj_id) and obj_id != OBJ_BOULDER_SET) or obj_id == OBJ_GUARD_FIRE:
                if self.vision_drop_prob > 0.0 and rng is not None and rng.random() < self.vision_drop_prob:
                    continue
                ex, ey = self._jitter(raw_ex, raw_ey, rng)
                prev = self._prev_obj_xy.get(slot)
                if prev is not None and prev[0] == obj_id:
                    evx_4f = ex - prev[1]
                    evy_4f = ey - prev[2]
                else:
                    evx_4f, evy_4f = 0.0, 0.0
                next_obj_xy[slot] = (obj_id, ex, ey)
                ego = _ego_geometry(ex, ey, evx_4f, evy_4f, px, py, lvx_4f, lvy_4f)
                row = np.zeros(HOSTILE_FEATURES, dtype=np.float32)
                row[0] = float(obj_id)
                row[1:12] = ego
                h_flash = (slot in flashing_slots) or (int(ram[ADDR_OBJ_INVINCIBILITY + slot]) > 0)
                row[12] = 1.0 if h_flash else 0.0
                hostile_rows.append((ego[2], row))

            elif obj_id == OBJ_DROPPED_ITEM:
                item_id = status
                ex, ey = self._jitter(raw_ex, raw_ey, rng)
                pkey = ("drop", slot)
                prev_p = self._prev_pickup_xy.get(pkey)
                if prev_p is not None and prev_p[0] == item_id:
                    pvx_4f, pvy_4f = ex - prev_p[1], ey - prev_p[2]
                else:
                    pvx_4f, pvy_4f = 0.0, 0.0
                next_pickup_xy[pkey] = (item_id, ex, ey)
                ego = _ego_geometry(ex, ey, pvx_4f, pvy_4f, px, py, lvx_4f, lvy_4f)
                row = np.zeros(PICKUP_FEATURES, dtype=np.float32)
                row[0] = float(SPRITE_PICKUP_OFFSET + item_id)
                row[1:12] = ego
                row[12] = 0.0
                pickup_rows.append((ego[2], row))

        # Room treasure pickup (visible when treasure_flag == 0 outside caves)
        if treasure_visible:
            ex, ey = self._jitter(treasure_x, treasure_y, rng)
            pkey = ("treasure", 0)
            prev_p = self._prev_pickup_xy.get(pkey)
            if prev_p is not None:
                pvx_4f, pvy_4f = ex - prev_p[1], ey - prev_p[2]
            else:
                pvx_4f, pvy_4f = 0.0, 0.0
            next_pickup_xy[pkey] = (0, ex, ey)
            ego = _ego_geometry(ex, ey, pvx_4f, pvy_4f, px, py, lvx_4f, lvy_4f)
            row = np.zeros(PICKUP_FEATURES, dtype=np.float32)
            row[0] = float(SPRITE_PICKUP_OFFSET + 0x3F)  # room treasure sprite marker
            row[1:12] = ego
            row[12] = 0.0
            pickup_rows.append((ego[2], row))

        # Cave shop wares / gift items (visible only when cave_flags shows items & pick-up bit set)
        if in_cave:
            cave_flags = int(ram[ADDR_CAVE_FLAGS])
            if (cave_flags & 0x05) == 0x05:
                for i in range(3):
                    ware = int(ram[ADDR_CAVE_ITEM_IDS + i]) & 0x3F
                    if ware != ITEM_NONE_CAVE and ware < NUM_ITEM_IDS:
                        price = int(ram[ADDR_CAVE_PRICES + i])
                        ex, ey = self._jitter(float(CAVE_WARE_XS[i]), float(CAVE_WARE_Y), rng)
                        ego = _ego_geometry(ex, ey, 0.0, 0.0, px, py, lvx_4f, lvy_4f)
                        row = np.zeros(PICKUP_FEATURES, dtype=np.float32)
                        row[0] = float(SPRITE_PICKUP_OFFSET + ware)
                        row[1:12] = ego
                        row[12] = float(price) / 255.0
                        pickup_rows.append((ego[2], row))

        self._prev_obj_xy = next_obj_xy
        self._prev_pickup_xy = next_pickup_xy

        # Player active weapons / bombs in slots $0E..$12
        weapon_rows: list[tuple[float, np.ndarray]] = []
        next_wpn_xy: dict[int, tuple[int, float, float]] = {}
        weapon_specs = (
            (SLOT_BEAM, ADDR_BEAM_ANIM),
            (SLOT_BOOMERANG, ADDR_BOOMERANG_ANIM),
            (SLOT_BOMB_1, ADDR_BOMB1_ANIM),
            (SLOT_BOMB_2, ADDR_BOMB2_ANIM),
            (SLOT_ARROW, ADDR_ARROW_ANIM),
        )
        for slot, anim_addr in weapon_specs:
            st = int(ram[anim_addr])
            wpn_sprite = 0
            flashing = False
            if slot == SLOT_BEAM:
                if st in (16, 17):
                    wpn_sprite = SPRITE_WPN_SWORD_BEAM
                    flashing = True
                elif st == 0x80:
                    wpn_sprite = SPRITE_WPN_MAGIC
            elif slot == SLOT_BOOMERANG:
                if 0x10 <= st <= 0x57:
                    wpn_sprite = SPRITE_WPN_BOOMERANG
            elif slot in (SLOT_BOMB_1, SLOT_BOMB_2):
                if st == 18:
                    wpn_sprite = SPRITE_WPN_BOMB
                elif st in (19, 20):
                    wpn_sprite = SPRITE_WPN_BOMB_BLAST
                    flashing = True
                elif (st & 0xF0) == 0x20:
                    wpn_sprite = SPRITE_WPN_CANDLE_FLAME
            elif slot == SLOT_ARROW:
                if 10 <= st <= 21:
                    wpn_sprite = SPRITE_WPN_ARROW
            if wpn_sprite == 0:
                continue
            ex, ey = self._jitter(float(ram[ADDR_OBJ_X + slot]), float(ram[ADDR_OBJ_Y + slot]), rng)
            prev_w = self._prev_wpn_xy.get(slot)
            if prev_w is not None and prev_w[0] == wpn_sprite:
                wvx_4f, wvy_4f = ex - prev_w[1], ey - prev_w[2]
            else:
                wvx_4f, wvy_4f = 0.0, 0.0
            next_wpn_xy[slot] = (wpn_sprite, ex, ey)
            ego = _ego_geometry(ex, ey, wvx_4f, wvy_4f, px, py, lvx_4f, lvy_4f)
            row = np.zeros(WEAPON_FEATURES, dtype=np.float32)
            row[0] = float(wpn_sprite)
            row[1:12] = ego
            row[12] = 1.0 if flashing else 0.0
            weapon_rows.append((ego[2], row))
        self._prev_wpn_xy = next_wpn_xy

        # Sort each pool nearest-first and pack into fixed masked tensors
        enemies = np.zeros((MAX_ENEMIES, ENEMY_FEATURES), dtype=np.float32)
        enemy_mask = np.zeros(MAX_ENEMIES, dtype=np.bool_)
        for i, (_, r) in enumerate(sorted(enemy_rows, key=lambda t: t[0])[:MAX_ENEMIES]):
            enemies[i] = r
            enemy_mask[i] = True

        hostile = np.zeros((MAX_HOSTILE, HOSTILE_FEATURES), dtype=np.float32)
        hostile_mask = np.zeros(MAX_HOSTILE, dtype=np.bool_)
        for i, (_, r) in enumerate(sorted(hostile_rows, key=lambda t: t[0])[:MAX_HOSTILE]):
            hostile[i] = r
            hostile_mask[i] = True

        weapons = np.zeros((MAX_WEAPONS, WEAPON_FEATURES), dtype=np.float32)
        weapon_mask = np.zeros(MAX_WEAPONS, dtype=np.bool_)
        for i, (_, r) in enumerate(sorted(weapon_rows, key=lambda t: t[0])[:MAX_WEAPONS]):
            weapons[i] = r
            weapon_mask[i] = True

        pickups = np.zeros((MAX_PICKUPS, PICKUP_FEATURES), dtype=np.float32)
        pickup_mask = np.zeros(MAX_PICKUPS, dtype=np.bool_)
        for i, (_, r) in enumerate(sorted(pickup_rows, key=lambda t: t[0])[:MAX_PICKUPS]):
            pickups[i] = r
            pickup_mask[i] = True

        # 5. Fair action masks
        allow_move, allow_weapon = compute_fair_action_masks(
            ram,
            move_mask_4,
            just_exited_cave=just_exited_cave,
            intent=intent,
        )

        # 6. Fair HUD minimap cursor (Hippocampus ONLY — excluded from ControlNet!)
        room_id = int(ram[ADDR_ROOM_ID]) & 0x7F
        col = room_id & 0x0F
        row_m = (room_id >> 4) & 0x0F
        is_ow = 1 if level == 0 else 0
        if level == 0:
            has_map = 0
            has_compass = 0
        elif level == 9:
            has_map = 1 if int(ram[ADDR_INV_MAP9]) != 0 else 0
            has_compass = 1 if int(ram[ADDR_INV_COMPASS9]) != 0 else 0
        else:
            bit = 1 << (level - 1)
            has_map = 1 if (int(ram[ADDR_INV_MAP]) & bit) != 0 else 0
            has_compass = 1 if (int(ram[ADDR_INV_COMPASS]) & bit) != 0 else 0

        if is_ow == 0 and has_compass:
            tri_room = int(ram[PRG_TRIFORCE_ROOM]) & 0x7F
            tri_col = tri_room & 0x0F
            tri_row = (tri_room >> 4) & 0x0F
        else:
            tri_col = -1
            tri_row = -1

        hud_map = np.array(
            [is_ow, col, row_m, tri_col, tri_row, has_map, has_compass],
            dtype=np.int16,
        )

        return {
            "link_hud": link_hud,
            "exits": exits,
            "grid": grid,
            "intent_vec": intent_vec,
            "goal_grid": goal_grid,
            "enemies": enemies,
            "enemy_mask": enemy_mask,
            "hostile": hostile,
            "hostile_mask": hostile_mask,
            "weapons": weapons,
            "weapon_mask": weapon_mask,
            "pickups": pickups,
            "pickup_mask": pickup_mask,
            "allow_move": allow_move,
            "allow_weapon": allow_weapon,
            "hud_map": hud_map,
        }


# ---------------------------------------------------------------------------
# Privileged Side-Channel (Training & Eval Metrics ONLY — NEVER fed to policy)
# ---------------------------------------------------------------------------

def compute_effective_enemy_hp(ram: np.ndarray) -> tuple[float, int, dict[int, int]]:
    """Compute privileged ``(effective_enemy_hp, living_count, alive_slots_by_id)``.

    - Filters strictly through killable monsters (excluding Hazards, Guard Fires,
      Manhandla center slot 5, and overworld endlessly-respawning Zoras).
    - Counts unsplit Zols (``0x13``) at ``3.0`` so sword-split (``3.0 -> 2*1.0 = 2.0``)
      and bomb vaporization (``3.0 -> 0.0``) both yield strictly positive HP reduction
      telescoping cleanly to ``0.0``.
    """
    level = int(ram[ADDR_LEVEL])
    total_hp = 0.0
    living = 0
    alive_slots: dict[int, int] = {}

    for slot in range(1, 0x0C):
        obj_id = int(ram[ADDR_OBJ_ID + slot])
        if obj_id == 0 or obj_id == OBJ_GUARD_FIRE or not is_monster_id(obj_id):
            continue
        if level == 0 and obj_id == ENEMY_ZORA:
            continue
        if obj_id == ENEMY_MANHANDLA and slot == 5:
            continue
        meta = int(ram[ADDR_OBJ_METASTATE + slot])
        if 0x10 <= meta <= 0x13:
            continue  # dying sparkle
        living += 1
        alive_slots[slot] = obj_id
        raw_hp = int(ram[ADDR_OBJ_HEALTH + slot]) >> 4
        if obj_id == ENEMY_ZOL:
            total_hp += 3.0
        elif obj_id in (ENEMY_DODONGO, ENEMY_DODONGO2):
            # Dodongo's ObjHealth stays 0xF0 even after swallowing Bomb #1; track $437 bomb hits & stun timer.
            bomb_hits = int(ram[ADDR_DODONGO_BOMB_HITS + slot])
            stunned = int(ram[ADDR_OBJ_STUN_TIMER + slot]) > 0
            if bomb_hits >= 2:
                total_hp += 0.5
            elif bomb_hits == 1 or stunned:
                total_hp += 1.0
            else:
                total_hp += 2.0
        else:
            total_hp += float(max(1, raw_hp))

    return total_hp, living, alive_slots


@dataclass
class PrivilegedSnapshot:
    events: np.ndarray                 # float32 [len(EVENT_NAMES)]
    probe: np.ndarray                  # float32 [len(PROBE_NAMES)]
    kills_by_enemy_type: dict[int, int]


class PrivilegedTracker:
    """Tracks privileged combat, survival, and resource events across steps."""

    def __init__(self) -> None:
        self.reset_state()

    def reset_state(self) -> None:
        self._loc: tuple[int, int, bool] = (0, 0, False)
        self._init_eff_hp: float = 0.0
        self._cum_damage_dealt: float = 0.0
        self._prev_eff_hp: float = 0.0
        self._prev_living: int = 0
        self._prev_slots: dict[int, int] = {}
        self._prev_hp_half: int = 0
        self._prev_bombs: int = 0
        self._prev_keys: int = 0
        self._prev_sword: int = 0
        self._prev_triforce: int = 0
        self._prev_sword_blocked: int = 0
        self._bomb_blast_active: list[bool] = [False, False]
        self._bomb_blast_dealt: list[float] = [0.0, 0.0]
        self._sword_swing_active: bool = False
        self._sword_swing_dealt: float = 0.0
        self._sword_beam_fired: bool = False

    @staticmethod
    def _location_tuple(ram: np.ndarray) -> tuple[int, int, bool]:
        level = int(ram[ADDR_LEVEL])
        room = int(ram[ADDR_ROOM_ID]) & 0x7F
        mode = int(ram[ADDR_MODE])
        in_sub = mode in (MODE_CAVE, MODE_SHORTCUT_CAVE, MODE_CELLAR)
        return (level, room, in_sub)

    def on_reset(
        self,
        ram: np.ndarray,
        intent: Intent | None = None,
        goal_grid: np.ndarray | None = None,
    ) -> PrivilegedSnapshot:
        self.reset_state()
        self._loc = self._location_tuple(ram)
        eff_hp, living, slots = compute_effective_enemy_hp(ram)
        self._init_eff_hp = eff_hp
        self._prev_eff_hp = eff_hp
        self._prev_living = living
        self._prev_slots = slots
        hp_half, _ = decode_hearts_half(ram)
        self._prev_hp_half = hp_half
        self._prev_bombs = int(ram[ADDR_INV_BOMBS])
        self._prev_keys = int(ram[ADDR_INV_KEYS])
        self._prev_sword = int(ram[ADDR_INV_SWORD])
        self._prev_triforce = bin(int(ram[ADDR_INV_TRIFORCE])).count("1")
        self._prev_sword_blocked = int(ram[ADDR_SWORD_BLOCKED_LONG]) | int(ram[ADDR_SWORD_BLOCKED])
        return PrivilegedSnapshot(
            events=np.zeros(len(EVENT_NAMES), dtype=np.float32),
            probe=self._build_probe(ram, eff_hp, living, intent=intent, goal_grid=goal_grid),
            kills_by_enemy_type={},
        )

    def _build_probe(
        self,
        ram: np.ndarray,
        eff_hp: float,
        living: int,
        *,
        intent: Intent | None = None,
        goal_grid: np.ndarray | None = None,
    ) -> np.ndarray:
        hp_half, max_hp_half = decode_hearts_half(ram)
        mode = int(ram[ADDR_MODE])
        in_sub = 1.0 if mode in (MODE_CAVE, MODE_SHORTCUT_CAVE, MODE_CELLAR) else 0.0
        blocked = 1.0 if (int(ram[ADDR_SWORD_BLOCKED_LONG]) != 0 or int(ram[ADDR_SWORD_BLOCKED]) != 0) else 0.0
        lx = int(ram[ADDR_OBJ_X])
        ly = int(ram[ADDR_OBJ_Y])
        nav_mode = 0.0 if (intent is None or intent.mode == IntentMode.COMBAT) else 1.0
        goal_val = 0.0
        if goal_grid is not None and nav_mode > 0.5:
            r0 = max(0, min(GRID_ROWS - 1, (ly - GAMEPLAY_START_Y) // 8))
            c0 = max(0, min(GRID_COLS - 1, lx // 8))
            r1 = min(GRID_ROWS, r0 + 2)
            c1 = min(GRID_COLS, c0 + 2)
            goal_val = float(goal_grid[r0:r1, c0:c1].max())
        return np.array(
            [
                eff_hp,
                self._init_eff_hp,
                float(living),
                float(hp_half),
                float(max_hp_half),
                float(int(ram[ADDR_INV_SWORD])),
                float(int(ram[ADDR_INV_BOMBS])),
                float(int(ram[ADDR_INV_KEYS])),
                float(int(ram[ADDR_INV_RUPEES])),
                float(bin(int(ram[ADDR_INV_TRIFORCE])).count("1")),
                float(int(ram[ADDR_LEVEL])),
                float(int(ram[ADDR_ROOM_ID]) & 0x7F),
                in_sub,
                blocked,
                float(lx),
                float(ly),
                goal_val,
                nav_mode,
            ],
            dtype=np.float32,
        )

    def on_step(
        self,
        ram: np.ndarray,
        intent: Intent,
        shield_blocks: int = 0,
        bubble_touched_4f: bool = False,
        sword_active_4f: bool = False,
        goal_grid: np.ndarray | None = None,
    ) -> PrivilegedSnapshot:
        loc = self._location_tuple(ram)
        exited_room = loc != self._loc
        eff_hp, living, slots = compute_effective_enemy_hp(ram)
        hp_half, _ = decode_hearts_half(ram)
        mode = int(ram[ADDR_MODE])
        dead = mode in (MODE_DYING, MODE_GAME_OVER)

        damage_dealt = 0.0
        kills = 0
        kills_by_type: dict[int, int] = {}
        room_cleared = 0.0

        if exited_room:
            # Re-latch room HP baseline on room transition (prevents -30 potential cliff!)
            self._loc = loc
            self._init_eff_hp = eff_hp
            self._cum_damage_dealt = 0.0
            self._bomb_blast_active = [False, False]
            self._bomb_blast_dealt = [0.0, 0.0]
            self._sword_swing_active = False
            self._sword_swing_dealt = 0.0
            self._sword_beam_fired = False
        else:
            if eff_hp < self._prev_eff_hp:
                damage_dealt = self._prev_eff_hp - eff_hp
                self._cum_damage_dealt += damage_dealt
            # Ratchet initial effective HP as spawn clouds materialize into full NES ObjHealth
            # (e.g., Darknuts 3->12, Aquamentus 1->6, Manhandla 1->16) without losing prior damage credit.
            self._init_eff_hp = max(self._init_eff_hp, eff_hp + self._cum_damage_dealt)
            for prev_slot, prev_id in self._prev_slots.items():
                if prev_slot not in slots:
                    kills += 1
                    kills_by_type[prev_id] = kills_by_type.get(prev_id, 0) + 1
            if self._prev_living > 0 and living == 0 and not dead:
                room_cleared = 1.0

        dmg_taken = max(0, self._prev_hp_half - hp_half)
        hp_gained = max(0, hp_half - self._prev_hp_half)

        cur_blocked = int(ram[ADDR_SWORD_BLOCKED_LONG]) | int(ram[ADDR_SWORD_BLOCKED])
        bubble_touched = 1.0 if (
            bubble_touched_4f or (cur_blocked != 0 and self._prev_sword_blocked == 0 and dmg_taken == 0)
        ) else 0.0

        bombs = int(ram[ADDR_INV_BOMBS])
        bombs_used = max(0, self._prev_bombs - bombs)
        bombs_wasted = 0.0
        for idx, anim_addr in enumerate((ADDR_BOMB1_ANIM, ADDR_BOMB2_ANIM)):
            st = int(ram[anim_addr])
            blasting = st in (19, 20)
            if blasting:
                self._bomb_blast_active[idx] = True
                self._bomb_blast_dealt[idx] += damage_dealt
            elif self._bomb_blast_active[idx]:
                # Blast finished this step
                if intent.mode == IntentMode.COMBAT and self._bomb_blast_dealt[idx] <= 0.0:
                    bombs_wasted += 1.0
                self._bomb_blast_active[idx] = False
                self._bomb_blast_dealt[idx] = 0.0

        sword_whiffs = 0.0
        sword_anim_now = int(ram[ADDR_SWORD_ANIM])
        beam_now = int(ram[ADDR_OBJ_ID + SLOT_BEAM])
        if sword_active_4f or sword_anim_now != 0:
            self._sword_swing_active = True
            self._sword_swing_dealt += damage_dealt
            if beam_now != 0:
                self._sword_beam_fired = True
        if self._sword_swing_active and sword_anim_now == 0:
            if self._sword_swing_dealt <= 0.0 and not self._sword_beam_fired and not exited_room:
                sword_whiffs = 1.0
            self._sword_swing_active = False
            self._sword_swing_dealt = 0.0
            self._sword_beam_fired = False

        keys = int(ram[ADDR_INV_KEYS])
        keys_gained = max(0, keys - self._prev_keys)
        sword = int(ram[ADDR_INV_SWORD])
        sword_gained = 1.0 if sword > self._prev_sword else 0.0
        triforce = bin(int(ram[ADDR_INV_TRIFORCE])).count("1")
        triforce_gained = float(max(0, triforce - self._prev_triforce))

        self._prev_eff_hp = eff_hp
        self._prev_living = living
        self._prev_slots = slots
        self._prev_hp_half = hp_half
        self._prev_bombs = bombs
        self._prev_keys = keys
        self._prev_sword = sword
        self._prev_triforce = triforce
        self._prev_sword_blocked = cur_blocked

        events = np.array(
            [
                damage_dealt,
                float(dmg_taken),
                float(hp_gained),
                float(kills),
                bubble_touched,
                float(bombs_used),
                bombs_wasted,
                float(shield_blocks),
                triforce_gained,
                room_cleared,
                1.0 if exited_room else 0.0,
                sword_gained,
                float(keys_gained),
                sword_whiffs,
            ],
            dtype=np.float32,
        )
        return PrivilegedSnapshot(
            events=events,
            probe=self._build_probe(ram, eff_hp, living, intent=intent, goal_grid=goal_grid),
            kills_by_enemy_type=kills_by_type,
        )
