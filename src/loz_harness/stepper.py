"""15 Hz turn-assisted micro-stepper over ``triforce._native.Game`` (zero Rust edits).

Implements §3.1 and §3.2 of zelda1_brainstorm_and_harness.md:
1. Auto-submenu B-item switching (0 gameplay frames charged, excluded from rgb_4f & room clock).
2. 4-frame gameplay window (frame_skip = 4) with $394 off-grid turn-alignment before A/B presses.
3. Auto-skipping uncontrollable scroll / cave / triforce transition modes (mode not in {5, 9, 11, 12, 8, 17}).
4. Python cave-mouth exit hysteresis latch (compensating for Session::press bypassing Executor).
5. Optional 4-frame RGB capture buffer [4, 240, 256, 3] for Vision parity / dataset export.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ._native_loader import load_native
from .constants import (
    ADDR_FLUTE_TIMER,
    ADDR_INV_ARROWS,
    ADDR_INV_BOMBS,
    ADDR_INV_BOW,
    ADDR_INV_CANDLE,
    ADDR_INV_FOOD,
    ADDR_INV_LETTER,
    ADDR_INV_MAGIC_BOOMERANG,
    ADDR_INV_POTION,
    ADDR_INV_WAND,
    ADDR_INV_WHISTLE,
    ADDR_INV_WOOD_BOOMERANG,
    ADDR_IS_UPDATING_MODE,
    ADDR_LEVEL,
    ADDR_MODE,
    ADDR_OBJ_DIR,
    ADDR_OBJ_ID,
    ADDR_OBJ_INVINCIBILITY,
    ADDR_OBJ_STATUS,
    ADDR_OBJ_X,
    ADDR_OBJ_Y,
    ADDR_PAUSE_STATE,
    ADDR_ROOM_BRIGHTENING,
    ADDR_ROOM_ID,
    ADDR_SEARCH_DIR,
    ADDR_SELECTED_ITEM,
    ADDR_SUBMENU_STATE,
    ADDR_SWORD_ANIM,
    ADDR_SWORD_BLOCKED,
    ADDR_SWORD_BLOCKED_LONG,
    B_ITEM_SLOTS,
    BTN_A,
    BTN_B,
    BTN_LEFT,
    BTN_NONE,
    BTN_RIGHT,
    BTN_START,
    BTN_UP,
    FRAME_HEIGHT,
    FRAME_SKIP,
    FRAME_WIDTH,
    GAME_OVER_MODES,
    GAMEPLAY_START_Y,
    MODE_CAVE,
    MODE_CELLAR,
    MODE_SHORTCUT_CAVE,
    MOVE_IDLE,
    MOVE_TO_BUTTON,
    MOVE_TO_RAM_DIR,
    PLAYABLE_MODES,
    STOP_SKIP_MODES,
    WEAPON_NONE,
    WEAPON_SWORD_A,
    WEAPON_TO_B_SLOT,
    is_shot_id,
)
from .intent import Intent
from .obs import DirectEngineExtractor, PrivilegedSnapshot, PrivilegedTracker

SEARCH_RIGHT = 1
SEARCH_LEFT = 2
SEARCH_UP = 8
LETTER_SLOT = 0x0F

MAX_OPEN_FRAMES = 80
MAX_SELECT_FRAMES = 12
MAX_CLOSE_FRAMES = 80
MAX_UNCONTROLLABLE_FRAMES = 2000
CAVE_COOLDOWN_FRAMES = 60
LINK_HALTED_FLAG = 0x40


# ---------------------------------------------------------------------------
# Exact NES submenu B-slot ring search (mirrors triforce/crates/zelda/src/submenu.rs)
# ---------------------------------------------------------------------------

def _submenu_holds(ram: np.ndarray, slot: int) -> bool:
    if slot == 0:
        return int(ram[ADDR_INV_WOOD_BOOMERANG]) != 0 or int(ram[ADDR_INV_MAGIC_BOOMERANG]) != 0
    if slot == 2:
        return int(ram[ADDR_INV_ARROWS]) != 0 and int(ram[ADDR_INV_BOW]) != 0
    if slot == 3:
        return False
    slot_addrs = {
        1: ADDR_INV_BOMBS,
        4: ADDR_INV_CANDLE,
        5: ADDR_INV_WHISTLE,
        6: ADDR_INV_FOOD,
        7: ADDR_INV_POTION,
        8: ADDR_INV_WAND,
    }
    addr = slot_addrs.get(slot)
    return addr is not None and int(ram[addr]) != 0


def _submenu_step_slot(slot: int, direction: int) -> int:
    d = direction & 3
    if d == 0:
        return slot
    return (slot + 1) % 9 if (d & 1) else (slot + 8) % 9


def submenu_search(ram: np.ndarray, from_slot: int, direction: int) -> int:
    slot = 7 if from_slot == LETTER_SLOT else from_slot
    tries = 10
    for _ in range(64):
        slot = _submenu_step_slot(slot, direction)
        if slot == 2 and int(ram[ADDR_INV_ARROWS]) != 0 and int(ram[ADDR_INV_BOW]) == 0:
            continue
        if slot == 7 and int(ram[ADDR_INV_POTION]) == 0 and int(ram[ADDR_INV_LETTER]) != 0:
            return LETTER_SLOT
        if _submenu_holds(ram, slot):
            return slot
        tries -= 1
        if tries == 0:
            break
    return 0


def submenu_way(ram: np.ndarray, from_slot: int, to_slot: int) -> tuple[int, int] | None:
    def _steps(direction: int) -> int | None:
        cur = from_slot
        for n in range(1, 10):
            cur = submenu_search(ram, cur, direction)
            if cur == to_slot:
                return n
        return None

    r = _steps(SEARCH_RIGHT)
    l = _steps(SEARCH_LEFT)
    if r is not None and l is not None:
        return (SEARCH_LEFT, l) if l < r else (SEARCH_RIGHT, r)
    if r is not None:
        return (SEARCH_RIGHT, r)
    if l is not None:
        return (SEARCH_LEFT, l)
    return None


def can_open_submenu(ram: np.ndarray) -> bool:
    return (
        int(ram[ADDR_MODE]) in PLAYABLE_MODES
        and int(ram[ADDR_FLUTE_TIMER]) == 0
        and int(ram[ADDR_ROOM_BRIGHTENING]) == 0
        and int(ram[ADDR_PAUSE_STATE]) == 0
        and int(ram[ADDR_SUBMENU_STATE]) == 0
    )


@dataclass
class StepOutcome:
    obs: dict[str, np.ndarray]
    privileged: PrivilegedSnapshot
    play_frames: int
    menu_frames: int
    skip_frames: int
    fresh_room: bool
    game_over: bool
    rgb_4f: np.ndarray | None = None  # (4, 240, 256, 3) uint8 if render=True


class ZeldaSession:
    """Single NES Zelda 1 session running the 15 Hz turn-assisted harness."""

    def __init__(
        self,
        seed: int = 0,
        render: bool = False,
        states_dir: str | None = None,
        vision_jitter_px: float = 0.0,
        vision_drop_prob: float = 0.0,
    ) -> None:
        self._native = load_native()
        self.render = bool(render)
        self.game = self._native.Game(
            seed=int(seed),
            render=self.render,
            states_dir=states_dir,
            look_ahead=False,
            route=None,
        )
        self.game.set_clips_allowed(False)
        self.extractor = DirectEngineExtractor(
            vision_jitter_px=vision_jitter_px,
            vision_drop_prob=vision_drop_prob,
        )
        self.privileged = PrivilegedTracker()
        self.rng = np.random.default_rng(seed)

        self.room_play_frames: int = 0
        self.episode_play_frames: int = 0
        self.episode_total_frames: int = 0
        self.episode_decisions: int = 0
        self._location: tuple[int, int, bool] = (0, 0, False)
        self._was_in_cave: bool = False
        self._just_exited_cave_latch: bool = False
        self._cave_exit_tile: tuple[int, int] | None = None
        self._rgb_4f: np.ndarray | None = (
            np.zeros((FRAME_SKIP, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            if self.render
            else None
        )

    @staticmethod
    def _loc_from_ram(ram: np.ndarray) -> tuple[int, int, bool]:
        level = int(ram[ADDR_LEVEL])
        room = int(ram[ADDR_ROOM_ID]) & 0x7F
        mode = int(ram[ADDR_MODE])
        return (level, room, mode in (MODE_CAVE, MODE_SHORTCUT_CAVE, MODE_CELLAR))

    @staticmethod
    def _link_tile(ram: np.ndarray) -> tuple[int, int]:
        return (int(ram[ADDR_OBJ_X]) // 8, (int(ram[ADDR_OBJ_Y]) - GAMEPLAY_START_Y) // 8)

    def _update_cave_latch(self, ram: np.ndarray) -> None:
        loc = self._loc_from_ram(ram)
        in_cave = loc[2]
        if in_cave:
            self._was_in_cave = True
            self._just_exited_cave_latch = False
            self._cave_exit_tile = None
        elif self._was_in_cave and not in_cave:
            self._was_in_cave = False
            self._just_exited_cave_latch = True
            self._cave_exit_tile = self._link_tile(ram)
        elif self._just_exited_cave_latch:
            if self._cave_exit_tile is None or self._link_tile(ram) != self._cave_exit_tile:
                self._just_exited_cave_latch = False
                self._cave_exit_tile = None

    def _skip_uncontrollable(
        self,
        frame_hook: Callable[[int, str, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> int:
        skipped = 0
        entered_cave_cooldown = False
        for _ in range(MAX_UNCONTROLLABLE_FRAMES):
            ram = self.game.ram()
            mode = int(ram[ADDR_MODE])
            if mode in GAME_OVER_MODES:
                break
            # Overworld cave entry: skip the uncontrollable stair descent (~60 frames where stale
            # Overworld enemies briefly remain in RAM) and the Old Man / Shopkeeper text-print
            # halt ($AC & 0x40), mirroring triforce Executor::skip_uncontrollable.
            if mode in (MODE_CAVE, MODE_SHORTCUT_CAVE):
                if not self._was_in_cave and not entered_cave_cooldown:
                    entered_cave_cooldown = True
                    for _ in range(CAVE_COOLDOWN_FRAMES):
                        if int(self.game.ram()[ADDR_MODE]) in GAME_OVER_MODES:
                            break
                        self.game.press(BTN_NONE, 1)
                        skipped += 1
                        if frame_hook is not None:
                            frame_hook(BTN_NONE, "skip", self.game.ram(), self.game.screen() if self.render else None)
                    continue
                if (int(ram[ADDR_OBJ_STATUS]) & LINK_HALTED_FLAG) != 0:
                    self.game.press(BTN_NONE, 1)
                    skipped += 1
                    if frame_hook is not None:
                        frame_hook(BTN_NONE, "skip", self.game.ram(), self.game.screen() if self.render else None)
                    continue
                break
            if mode == MODE_CELLAR and int(ram[ADDR_IS_UPDATING_MODE]) == 0:
                self.game.press(BTN_NONE, 1)
                skipped += 1
                if frame_hook is not None:
                    frame_hook(BTN_NONE, "skip", self.game.ram(), self.game.screen() if self.render else None)
                continue
            if mode in STOP_SKIP_MODES:
                break
            self.game.press(BTN_NONE, 1)
            skipped += 1
            if frame_hook is not None:
                frame_hook(BTN_NONE, "skip", self.game.ram(), self.game.screen() if self.render else None)
        return skipped

    def _select_b_item(
        self,
        target_slot: int,
        frame_hook: Callable[[int, str, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> int:
        ram = self.game.ram()
        if int(ram[ADDR_SELECTED_ITEM]) == target_slot:
            return 0
        if not can_open_submenu(ram):
            return 0
        if submenu_way(ram, int(ram[ADDR_SELECTED_ITEM]), target_slot) is None:
            return 0

        def _press_menu(pad: int) -> np.ndarray:
            self.game.press(pad, 1)
            r = self.game.ram()
            if frame_hook is not None:
                frame_hook(pad, "menu", r, self.game.screen() if self.render else None)
            return r

        start_frame = int(self.game.frame)
        active_state = 8 if int(ram[ADDR_LEVEL]) == 0 else 7
        ram = _press_menu(BTN_START)
        if int(ram[ADDR_SUBMENU_STATE]) == 0:
            ram = _press_menu(BTN_START)

        if int(ram[ADDR_SUBMENU_STATE]) != 0:
            for _ in range(MAX_OPEN_FRAMES):
                if int(ram[ADDR_SUBMENU_STATE]) == active_state:
                    break
                ram = _press_menu(BTN_NONE)

            for _ in range(MAX_SELECT_FRAMES):
                if int(ram[ADDR_SUBMENU_STATE]) != active_state:
                    break
                selected = int(ram[ADDR_SELECTED_ITEM])
                way = submenu_way(ram, selected, target_slot) if selected != target_slot else None
                if way is None:
                    ram = _press_menu(BTN_START)
                    break
                direction, _ = way
                search_dir = int(ram[ADDR_SEARCH_DIR])
                pad = BTN_RIGHT if direction == SEARCH_RIGHT else BTN_LEFT
                if search_dir == direction:
                    pad |= BTN_UP
                if submenu_search(ram, selected, direction) == target_slot:
                    pad |= BTN_START
                ram = _press_menu(pad)

            for _ in range(MAX_CLOSE_FRAMES):
                if int(ram[ADDR_SUBMENU_STATE]) == 0:
                    break
                ram = _press_menu(BTN_NONE)

        return int(self.game.frame) - start_frame

    @staticmethod
    def resolve_b_item_slot(item: str | int) -> int:
        if isinstance(item, int):
            return int(item)
        key = str(item).strip().lower()
        if key not in B_ITEM_SLOTS:
            raise ValueError(f"Unknown B-item {item!r}; valid: {sorted(B_ITEM_SLOTS)}")
        return B_ITEM_SLOTS[key]

    def equip_item(
        self,
        item: str | int,
        *,
        via_menu: bool = True,
        frame_hook: Callable[[int, str, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> int:
        """Cortex / scenario helper to equip a B-item (``"boomerang"``, ``"bomb"``, ``"bow"``, ...).

        When ``via_menu=True`` (real-play Cortex shortcut), runs the deterministic NES ``START``
        submenu swap (0 gameplay frames charged to ``room_play_frames``).
        When ``via_menu=False`` (scenario initialization), pokes ``selected_item`` directly.
        Returns the number of NES menu frames spent.
        """
        target_slot = self.resolve_b_item_slot(item)
        ram = self.game.ram()
        if int(ram[ADDR_SELECTED_ITEM]) == target_slot:
            return 0
        if not via_menu:
            self.game.apply_ram({"selected_item": target_slot})
            return 0
        menu_frames = self._select_b_item(target_slot, frame_hook=frame_hook)
        self.episode_total_frames += menu_frames
        return menu_frames

    def reset(
        self,
        state: str | None = None,
        *,
        power_on: bool = False,
        boot_delay: int = 0,
        randomize_rng: bool = True,
        ram_overrides: dict[str, int] | None = None,
        health_half: int | None = None,
        max_containers: int | None = None,
        seed: int | None = None,
        intent: Intent | None = None,
    ) -> StepOutcome:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        active_intent = intent if intent is not None else Intent.combat()
        overrides = dict(ram_overrides) if ram_overrides else {}
        if active_intent.equip_b_item is not None and "selected_item" not in overrides:
            overrides["selected_item"] = self.resolve_b_item_slot(active_intent.equip_b_item)
        if health_half is not None or max_containers is not None:
            containers = max_containers if max_containers is not None else 3
            hh = health_half if health_half is not None else (2 * containers)
            hh = max(1, min(2 * containers, hh))
            overrides.update(self._native.hearts_encoding(hh, containers))

        if power_on:
            # boot() requires a fresh powered-on Game instance
            self.game = self._native.Game(
                seed=int(seed if seed is not None else self.rng.integers(0, 2**31 - 1)),
                render=self.render,
                look_ahead=False,
                route=None,
            )
            self.game.set_clips_allowed(False)
            self.game.boot(name="LINK", delay=int(boot_delay))
            if overrides:
                self.game.apply_ram(overrides)
        else:
            if state is None:
                raise ValueError("Either `state` or `power_on=True` must be specified.")
            load_seed = int(seed) if seed is not None else int(self.rng.integers(0, 2**31 - 1))
            self.game.load(
                state,
                randomize_rng=randomize_rng,
                ram_overrides=overrides if overrides else None,
                seed=load_seed,
            )

        ram = self.game.ram()
        self.room_play_frames = 0
        self.episode_play_frames = 0
        self.episode_total_frames = 0
        self.episode_decisions = 0
        self._location = self._loc_from_ram(ram)
        self._was_in_cave = self._location[2]
        self._just_exited_cave_latch = False
        self._cave_exit_tile = None

        if self.render and self._rgb_4f is not None:
            frame_rgb = self.game.screen()
            for i in range(FRAME_SKIP):
                self._rgb_4f[i] = frame_rgb

        self.extractor.reset()
        obs = self.extractor.extract(
            ram=ram,
            move_mask_4=self.game.mask[11:15],
            intent=active_intent,
            room_elapsed_s=0.0,
            fresh_room=True,
            just_exited_cave=self._just_exited_cave_latch,
            flashing_slots_4f=set(),
            link_flashing_4f=int(ram[ADDR_OBJ_INVINCIBILITY]) > 0,
            rng=self.rng,
        )
        priv = self.privileged.on_reset(ram, intent=active_intent, goal_grid=obs["goal_grid"])
        return StepOutcome(
            obs=obs,
            privileged=priv,
            play_frames=0,
            menu_frames=0,
            skip_frames=0,
            fresh_room=True,
            game_over=int(ram[ADDR_MODE]) in GAME_OVER_MODES,
            rgb_4f=self._rgb_4f.copy() if self._rgb_4f is not None else None,
        )

    def step_15hz(
        self,
        move_face: int,
        use_weapon: int,
        intent: Intent | None = None,
        frame_hook: Callable[[int, str, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> StepOutcome:
        """Execute one 15 Hz Cerebellum decision (`frame_skip = 4`) with turn-assist.

        The Cerebellum never presses ``START`` to open the inventory/map submenu;
        B-item swaps are performed exclusively by Cortex via :meth:`equip_item`.
        """
        active_intent = intent if intent is not None else Intent.combat()
        move_face = int(move_face)
        use_weapon = int(use_weapon)
        dir_btn = MOVE_TO_BUTTON[move_face]

        menu_frames = 0

        # 4-frame gameplay window with $394 off-grid turn-align helper
        flashing_slots: set[int] = set()
        link_flashing = False
        bubble_touched_4f = False
        sword_active_4f = False
        shield_blocks = 0
        play_frames = 0

        weapon_btn = BTN_NONE
        if use_weapon == WEAPON_SWORD_A:
            weapon_btn = BTN_A
        elif use_weapon in WEAPON_TO_B_SLOT:
            weapon_btn = BTN_B

        want_ram_dir = MOVE_TO_RAM_DIR[move_face]
        weapon_pressed_frames = 0
        ram = self.game.ram()
        prev_sword_blocked = int(ram[ADDR_SWORD_BLOCKED_LONG]) | int(ram[ADDR_SWORD_BLOCKED])
        prev_shots = self._active_shots(ram)

        for f in range(FRAME_SKIP):
            if int(ram[ADDR_MODE]) not in PLAYABLE_MODES:
                break

            if weapon_btn == BTN_NONE:
                pad = dir_btn
            else:
                cur_facing = int(ram[ADDR_OBJ_DIR])
                need_turn = (move_face != MOVE_IDLE) and (cur_facing != want_ram_dir)
                if need_turn and f < FRAME_SKIP - 1:
                    # Walk 1-3 frames along the 8px grid rail to turn BEFORE firing A/B!
                    pad = dir_btn
                elif weapon_pressed_frames < 2:
                    # Hold weapon button up to 2 frames (absorbs NES lag frames cleanly)
                    if weapon_pressed_frames == 1 and use_weapon == WEAPON_SWORD_A and int(ram[ADDR_SWORD_ANIM]) != 0:
                        pad = dir_btn
                    else:
                        pad = dir_btn | weapon_btn
                        weapon_pressed_frames += 1
                else:
                    pad = dir_btn

            self.game.press(pad, 1)
            play_frames += 1
            ram = self.game.ram()

            frame_rgb = self.game.screen() if self.render else None
            if frame_rgb is not None and self._rgb_4f is not None:
                self._rgb_4f[f] = frame_rgb
            if frame_hook is not None:
                frame_hook(pad, "play", ram, frame_rgb)

            # Track 4-frame flashing and sword activity
            if int(ram[ADDR_OBJ_INVINCIBILITY]) > 0:
                link_flashing = True
            if int(ram[ADDR_SWORD_ANIM]) != 0:
                sword_active_4f = True
            for slot in range(1, 0x0C):
                if int(ram[ADDR_OBJ_INVINCIBILITY + slot]) > 0:
                    flashing_slots.add(slot)

            # Track Bubble touch inside the 4-frame window
            cur_blocked = int(ram[ADDR_SWORD_BLOCKED_LONG]) | int(ram[ADDR_SWORD_BLOCKED])
            if cur_blocked != 0 and prev_sword_blocked == 0:
                bubble_touched_4f = True
            prev_sword_blocked = cur_blocked

            # Lightweight passive shield-block detection (hostile blockable shot vanishes at Link with no dmg)
            cur_shots = self._active_shots(ram)
            if weapon_btn == BTN_NONE and int(ram[ADDR_SWORD_ANIM]) == 0 and int(ram[ADDR_OBJ_INVINCIBILITY]) == 0:
                lx, ly = int(ram[ADDR_OBJ_X]), int(ram[ADDR_OBJ_Y])
                for s_slot, (sx, sy) in prev_shots.items():
                    if s_slot not in cur_shots and abs(sx - lx) <= 18 and abs(sy - ly) <= 18:
                        shield_blocks += 1
            prev_shots = cur_shots

            # Stop early if room scroll or game-over triggered mid-window
            if int(ram[ADDR_MODE]) not in PLAYABLE_MODES:
                if self.render and self._rgb_4f is not None:
                    last_frame = self._rgb_4f[f]
                    for rem in range(f + 1, FRAME_SKIP):
                        self._rgb_4f[rem] = last_frame
                break

        # 3. Auto-skip uncontrollable scroll / cave / triforce transition modes
        skip_frames = self._skip_uncontrollable(frame_hook=frame_hook)
        ram = self.game.ram()

        # 4. Update cave-mouth hysteresis & room-relative clock
        new_loc = self._loc_from_ram(ram)
        fresh_room = new_loc != self._location
        self._location = new_loc
        self._update_cave_latch(ram)

        if fresh_room:
            self.room_play_frames = 0
        else:
            self.room_play_frames += play_frames
        self.episode_play_frames += play_frames
        self.episode_total_frames += play_frames + menu_frames + skip_frames
        self.episode_decisions += 1

        # 5. Extract zobs_v1 and privileged telemetry
        obs = self.extractor.extract(
            ram=ram,
            move_mask_4=self.game.mask[11:15],
            intent=active_intent,
            room_elapsed_s=self.room_play_frames / 60.0,
            fresh_room=fresh_room,
            just_exited_cave=self._just_exited_cave_latch,
            flashing_slots_4f=flashing_slots,
            link_flashing_4f=link_flashing,
            rng=self.rng,
        )
        priv = self.privileged.on_step(
            ram=ram,
            intent=active_intent,
            shield_blocks=shield_blocks,
            bubble_touched_4f=bubble_touched_4f,
            sword_active_4f=sword_active_4f,
            goal_grid=obs["goal_grid"],
        )
        return StepOutcome(
            obs=obs,
            privileged=priv,
            play_frames=play_frames,
            menu_frames=menu_frames,
            skip_frames=skip_frames,
            fresh_room=fresh_room,
            game_over=int(ram[ADDR_MODE]) in GAME_OVER_MODES,
            rgb_4f=self._rgb_4f.copy() if self._rgb_4f is not None else None,
        )

    @staticmethod
    def _active_shots(ram: np.ndarray) -> dict[int, tuple[int, int]]:
        shots: dict[int, tuple[int, int]] = {}
        for slot in range(1, 0x0C):
            obj_id = int(ram[ADDR_OBJ_ID + slot])
            if is_shot_id(obj_id):
                shots[slot] = (int(ram[ADDR_OBJ_X + slot]), int(ram[ADDR_OBJ_Y + slot]))
        return shots
