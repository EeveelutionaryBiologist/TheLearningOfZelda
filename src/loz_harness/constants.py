"""NES Zelda 1 RAM constants, action enums, and zobs_v1 schema layout constants.

Every RAM address and constant here is verified against ``triforce/crates/zelda/src/``.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Observation schema version & tensor shapes (zobs_v1)
# ---------------------------------------------------------------------------
OBS_VERSION = "zobs_v1"

FRAME_HEIGHT = 240
FRAME_WIDTH = 256
PLAYFIELD_Y_OFFSET = 64
PLAYFIELD_HEIGHT = 176
GAMEPLAY_START_Y = 56  # triforce tile row origin (y - 56) // 8

GRID_ROWS = 22
GRID_COLS = 32

LINK_HUD_DIM = 39
EXIT_SLOTS = 5
EXIT_FEATURES = 6
INTENT_DIM = 17

MAX_ENEMIES = 12
ENEMY_FEATURES = 21

MAX_HOSTILE = 16
HOSTILE_FEATURES = 13

MAX_WEAPONS = 8
WEAPON_FEATURES = 13

MAX_PICKUPS = 8
PICKUP_FEATURES = 13

HUD_MAP_DIM = 7

# ---------------------------------------------------------------------------
# Action space: MultiDiscrete([5, 6]) @ 15 Hz (frame_skip = 4)
# ---------------------------------------------------------------------------
FRAME_SKIP = 4
ACTION_NVEC = (5, 6)

# Head 0: move_face
MOVE_IDLE = 0
MOVE_N = 1
MOVE_S = 2
MOVE_W = 3
MOVE_E = 4
MOVE_NAMES = ("IDLE", "N", "S", "W", "E")

# Head 1: use_weapon
WEAPON_NONE = 0
WEAPON_SWORD_A = 1
WEAPON_BOMB_B = 2
WEAPON_BOOMERANG_B = 3
WEAPON_ARROW_B = 4
WEAPON_CANDLE_B = 5
WEAPON_NAMES = ("NONE", "SWORD_A", "BOMB_B", "BOOMERANG_B", "ARROW_B", "CANDLE_B")

# NES controller button bitmasks (zelda::executor::buttons)
BTN_NONE = 0x00
BTN_A = 0x01
BTN_B = 0x02
BTN_SELECT = 0x04
BTN_START = 0x08
BTN_UP = 0x10
BTN_DOWN = 0x20
BTN_LEFT = 0x40
BTN_RIGHT = 0x80

MOVE_TO_BUTTON = (BTN_NONE, BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT)

# RAM facing encoding ($98 ObjDir: E=1, W=2, S=4, N=8)
RAM_DIR_E = 1
RAM_DIR_W = 2
RAM_DIR_S = 4
RAM_DIR_N = 8

MOVE_TO_RAM_DIR = (0, RAM_DIR_N, RAM_DIR_S, RAM_DIR_W, RAM_DIR_E)
RAM_DIR_TO_MOVE = {
    RAM_DIR_N: MOVE_N,
    RAM_DIR_S: MOVE_S,
    RAM_DIR_W: MOVE_W,
    RAM_DIR_E: MOVE_E,
}
RAM_DIR_TO_INDEX = {
    RAM_DIR_N: 0,
    RAM_DIR_S: 1,
    RAM_DIR_W: 2,
    RAM_DIR_E: 3,
}
RAM_DIR_UNIT_VEC = {
    RAM_DIR_N: (0.0, -1.0),
    RAM_DIR_S: (0.0, 1.0),
    RAM_DIR_W: (-1.0, 0.0),
    RAM_DIR_E: (1.0, 0.0),
}

# B-item slot numbers in SelectedItemSlot ($656)
B_ITEM_SLOTS: dict[str, int] = {
    "boomerang": 0,
    "bomb": 1,
    "bombs": 1,
    "arrow": 2,
    "arrows": 2,
    "bow": 2,
    "candle": 4,
    "recorder": 5,
    "whistle": 5,
    "food": 6,
    "potion": 7,
    "wand": 8,
}
WEAPON_TO_B_SLOT = {
    WEAPON_BOOMERANG_B: 0,
    WEAPON_BOMB_B: 1,
    WEAPON_ARROW_B: 2,
    WEAPON_CANDLE_B: 4,
}
B_SLOT_TO_INDEX = {
    0: 1,  # boomerang
    1: 2,  # bomb
    2: 3,  # arrow
    4: 4,  # candle
    5: 5,  # recorder
    6: 6,  # food
    7: 7,  # potion
    8: 8,  # wand
}

# ---------------------------------------------------------------------------
# NES Game Modes ($12)
# ---------------------------------------------------------------------------
MODE_DUNGEON_TRANSITION = 2
MODE_REVEAL = 3
MODE_SCROLL_COMPLETE = 4
MODE_GAMEPLAY = 5
MODE_SCROLL_START = 6
MODE_SCROLL = 7
MODE_GAME_OVER = 8
MODE_UNDERGROUND = 9
MODE_CELLAR = MODE_UNDERGROUND
MODE_UNDERGROUND_TRANSITION = 10
MODE_CAVE = 11
MODE_SHORTCUT_CAVE = 12
MODE_CAVE_TRANSITION = 16
MODE_DYING = 17
MODE_HOLDING_TRIFORCE = 18

PLAYABLE_MODES = frozenset({MODE_GAMEPLAY, MODE_UNDERGROUND, MODE_CAVE, MODE_SHORTCUT_CAVE})
GAME_OVER_MODES = frozenset({MODE_DYING, MODE_GAME_OVER})
STOP_SKIP_MODES = PLAYABLE_MODES | GAME_OVER_MODES

# ---------------------------------------------------------------------------
# RAM / PRG-RAM offsets (10,240-byte image: 0x0000..0x07FF + 0x6000..0x7FFF at -0x5800)
# ---------------------------------------------------------------------------
SRAM_OFFSET = 0x5800
TILE_LAYOUT_OFFSET = 0x0D30  # $6530 - $5800, column-major [32][22]

ADDR_LEVEL = 0x010
ADDR_IS_UPDATING_MODE = 0x011
ADDR_MODE = 0x012
ADDR_FLUTE_TIMER = 0x03C
ADDR_OBJ_STUN_TIMER = 0x03D
ADDR_SWORD_BLOCKED_LONG = 0x04C
ADDR_DOORWAY_DIR = 0x053
ADDR_TRIGGERED_DOOR_CMD = 0x054
ADDR_LADDER_SLOT = 0x064

ADDR_OBJ_X = 0x070
ADDR_OBJ_Y = 0x084
ADDR_OBJ_DIR = 0x098
ADDR_OBJ_STATUS = 0x0AC
ADDR_LINK_SHOVE_DIR = 0x0C0

ADDR_SWORD_ANIM = 0x0B9
ADDR_BEAM_ANIM = 0x0BA
ADDR_BOOMERANG_ANIM = 0x0BB
ADDR_BOMB1_ANIM = 0x0BC
ADDR_BOMB2_ANIM = 0x0BD
ADDR_ARROW_ANIM = 0x0BE
ADDR_TREASURE_FLAG = 0x0BF
ADDR_TREASURE_X = 0x083
ADDR_TREASURE_Y = 0x097

ADDR_PAUSE_STATE = 0x0E0
ADDR_SUBMENU_STATE = 0x0E1
ADDR_ROOM_ID = 0x0EB
ADDR_CUR_OPENED_DOORS = 0x0EE
ADDR_SEARCH_DIR = 0x0EF

ADDR_FIRST_UNWALKABLE = 0x34A
ADDR_IS_ROOM_ALL_DEAD = 0x34D
ADDR_ROOM_OBJ_COUNT = 0x34E
ADDR_OBJ_ID = 0x34F
ADDR_LINK_GRID_OFFSET = 0x394
ADDR_ITEM_TIMER = 0x3A8
ADDR_OBJ_METASTATE = 0x405

ADDR_CAVE_FLAGS = 0x413
ADDR_CAVE_ITEM_IDS = 0x422
ADDR_CAVE_PRICES = 0x430
ADDR_DODONGO_BOMB_HITS = 0x437

ADDR_OBJ_HEALTH = 0x485
ADDR_OBJ_ATTR = 0x4A0
ADDR_OBJ_INVINCIBILITY = 0x4F0
ADDR_LINK_PARALYZED = 0x512
ADDR_HAS_USED_CANDLE = 0x513
ADDR_ROOM_BRIGHTENING = 0x51E
ADDR_SWORD_BLOCKED = 0x52E

ADDR_SELECTED_ITEM = 0x656
ADDR_INV_SWORD = 0x657
ADDR_INV_BOMBS = 0x658
ADDR_INV_ARROWS = 0x659
ADDR_INV_BOW = 0x65A
ADDR_INV_CANDLE = 0x65B
ADDR_INV_WHISTLE = 0x65C
ADDR_INV_FOOD = 0x65D
ADDR_INV_POTION = 0x65E
ADDR_INV_WAND = 0x65F
ADDR_INV_RING = 0x662
ADDR_INV_LADDER = 0x663
ADDR_INV_MAGIC_KEY = 0x664
ADDR_INV_LETTER = 0x666
ADDR_INV_COMPASS = 0x667
ADDR_INV_MAP = 0x668
ADDR_INV_COMPASS9 = 0x669
ADDR_INV_MAP9 = 0x66A
ADDR_INV_CLOCK = 0x66C
ADDR_INV_RUPEES = 0x66D
ADDR_INV_KEYS = 0x66E
ADDR_HEARTS_AND_CONTAINERS = 0x66F
ADDR_PARTIAL_HEARTS = 0x670
ADDR_INV_TRIFORCE = 0x671
ADDR_INV_WOOD_BOOMERANG = 0x674
ADDR_INV_MAGIC_BOOMERANG = 0x675
ADDR_INV_MAGIC_SHIELD = 0x676
ADDR_INV_BOMB_MAX = 0x67C

# PRG-RAM offsets (already subtracted by SRAM_OFFSET = 0x5800)
PRG_ATTR_OFFSETS = (
    0x687E - SRAM_OFFSET,
    0x68FE - SRAM_OFFSET,
    0x697E - SRAM_OFFSET,
    0x69FE - SRAM_OFFSET,
    0x6A7E - SRAM_OFFSET,
    0x6AFE - SRAM_OFFSET,
)
PRG_START_ROOM = 0x6BAD - SRAM_OFFSET
PRG_TRIFORCE_ROOM = 0x6BAE - SRAM_OFFSET
PRG_WORLD_FLAGS_PTR = 0x6BAF - SRAM_OFFSET

# Player weapon object slots ($0D..$12)
SLOT_SWORD = 0x0D
SLOT_BEAM = 0x0E
SLOT_BOOMERANG = 0x0F
SLOT_BOMB_1 = 0x10
SLOT_BOMB_2 = 0x11
SLOT_ARROW = 0x12
SLOT_ROOM_ITEM = 0x13

# ---------------------------------------------------------------------------
# Object classification (zelda::enums::ObjectClass)
# ---------------------------------------------------------------------------
OBJ_BOULDER_SET = 0x1F
OBJ_BOULDER = 0x20
OBJ_GUARD_FIRE = 0x3F
OBJ_STANDING_FIRE = 0x40
OBJ_TRAP = 0x49
OBJ_TRAP2 = 0x4A
OBJ_DROPPED_ITEM = 0x60

ENEMY_RED_LEEVER = 0x10
ENEMY_BLUE_LEEVER = 0x0F
ENEMY_ZORA = 0x11
ENEMY_VIRE = 0x12
ENEMY_ZOL = 0x13
ENEMY_GREEN_GEL = 0x14
ENEMY_BLUE_GEL = 0x15
ENEMY_BLUE_KEESE = 0x1B
ENEMY_RED_KEESE = 0x1C
ENEMY_WALLMASTER = 0x27
ENEMY_STALFOS = 0x2A
ENEMY_BUBBLE = 0x2B
ENEMY_BLUE_BUBBLE = 0x2C
ENEMY_RED_BUBBLE = 0x2D
ENEMY_GIBDO = 0x30
ENEMY_DODONGO = 0x31
ENEMY_DODONGO2 = 0x32
ENEMY_LIKE_LIKE = 0x17
ENEMY_MANHANDLA = 0x3C
ENEMY_AQUAMENTUS = 0x3D
ENEMY_GLEEOK_HEAD = 0x46

ITEM_CARRIER_TYPES = frozenset({ENEMY_LIKE_LIKE, ENEMY_STALFOS, ENEMY_GIBDO})

HAZARD_IDS = frozenset({
    OBJ_BOULDER_SET,
    OBJ_BOULDER,
    OBJ_TRAP,
    OBJ_TRAP2,
    OBJ_STANDING_FIRE,
    ENEMY_GLEEOK_HEAD,
    ENEMY_BUBBLE,
    ENEMY_BLUE_BUBBLE,
    ENEMY_RED_BUBBLE,
})

OTHER_NON_MONSTER_IDS = frozenset({0x19, 0x29, 0x2E, 0x2F, 0x35, 0x36, 0x37})


def is_monster_id(obj_id: int) -> bool:
    if obj_id < 0x01 or obj_id > 0x48:
        return False
    return obj_id not in HAZARD_IDS and obj_id not in OTHER_NON_MONSTER_IDS


def is_hazard_id(obj_id: int) -> bool:
    return obj_id in HAZARD_IDS


def is_shot_id(obj_id: int) -> bool:
    return 0x53 <= obj_id <= 0x5C


def is_enemy_visible(obj_id: int, spawn_state: int, status: int) -> bool:
    """Strict visual presence test matching NES screen rendering.

    Omits submerged Zoras, burrowed Leevers, off-screen Wallmasters, and finished death sparkles.
    Spawning clouds (spawn_state 1..4) ARE visibly rendered as clouds on screen and flagged via
    ``spawning_cloud = 1.0``.
    """
    if obj_id == 0:
        return False
    # Death sparkle ($10..$13) is not a living enemy; omit once dying
    if 0x10 <= spawn_state <= 0x13:
        return False
    if obj_id in (ENEMY_RED_LEEVER, ENEMY_BLUE_LEEVER):
        return status == 3
    if obj_id == ENEMY_ZORA:
        return 2 <= status <= 4
    if obj_id == ENEMY_WALLMASTER:
        return status == 1
    return spawn_state == 0 or (1 <= spawn_state <= 4)


# ---------------------------------------------------------------------------
# Fair playfield grid tile classes (zobs_v1, 8 classes: 0..7)
# ---------------------------------------------------------------------------
TILE_WALKABLE = 0
TILE_WALL = 1
TILE_BLOCK = 2
TILE_WATER = 3
TILE_STAIRS_CAVE = 4
TILE_OPEN_DOOR = 5
TILE_CLOSED_DOOR = 6
TILE_STATUE_ROCK = 7
NUM_TILE_CLASSES = 8

# ---------------------------------------------------------------------------
# Episode termination reasons (mirroring bota_harness.protocol.REASONS)
# ---------------------------------------------------------------------------
REASONS = (
    "none",
    "death",
    "room_clear",
    "exited_room",
    "triforce",
    "goal_reached",
    "time_limit",
    "fault",
    "no_damage",
)
REASON_NONE = 0
REASON_DEATH = 1
REASON_ROOM_CLEAR = 2
REASON_EXITED_ROOM = 3
REASON_TRIFORCE = 4
REASON_GOAL_REACHED = 5
REASON_TIME_LIMIT = 6
REASON_FAULT = 7
REASON_NO_DAMAGE = 8

# ---------------------------------------------------------------------------
# Stable synthetic sprite IDs for weapons & pickups inside zobs_v1 pools
# (Enemies & hostile shots/hazards use their native NES object ID 0x01..0x68 directly;
#  player weapons use 0x70..0x78; pickups use 0x80 + item_id.)
# ---------------------------------------------------------------------------
SPRITE_WPN_SWORD_BEAM = 0x70
SPRITE_WPN_BOOMERANG = 0x71
SPRITE_WPN_BOMB = 0x72
SPRITE_WPN_BOMB_BLAST = 0x73
SPRITE_WPN_ARROW = 0x74
SPRITE_WPN_CANDLE_FLAME = 0x75
SPRITE_WPN_MAGIC = 0x76
SPRITE_PICKUP_OFFSET = 0x80
