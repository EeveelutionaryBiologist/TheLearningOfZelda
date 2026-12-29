"""Vectorized multi-worker Gymnasium environment over ``triforce._native.Game``."""
from __future__ import annotations

import hashlib
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import traceback
from typing import Any, Mapping, Sequence

import gymnasium as gym
from gymnasium.vector import AutoresetMode
import numpy as np

from .constants import (
    ACTION_NVEC,
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    REASON_DEATH,
    REASON_EXITED_ROOM,
    REASON_FAULT,
    REASON_GOAL_REACHED,
    REASON_NO_DAMAGE,
    REASON_NONE,
    REASON_ROOM_CLEAR,
    REASON_TIME_LIMIT,
    REASON_TRIFORCE,
    REASONS,
    SPRITE_WPN_BOMB_BLAST,
    TILE_BLOCK,
)
from .intent import Intent, IntentMode
from .obs import EVENT_NAMES, PROBE_NAMES, zobs_v1_gym_space
from .scenario import Scenario
from .stepper import StepOutcome, ZeldaSession
from .task import Columns, EpisodeResult, StepData, Task

MAX_RECOMMENDED_WORKERS = 14  # 7950X3D headroom rule (keep >= 1 core free)


def state_signature(ram: np.ndarray, play_frames: int, decisions: int) -> str:
    """Compact deterministic SHA-1 digest of the live NES state at episode end."""
    h = hashlib.sha1()
    h.update(ram.tobytes())
    h.update(int(play_frames).to_bytes(8, "little"))
    h.update(int(decisions).to_bytes(8, "little"))
    return h.hexdigest()[:16]


def _exit_matches_direction(
    prev_loc: tuple[int, int, int],
    cur_loc: tuple[int, int, int],
    direction: str | None,
) -> bool:
    if direction is None:
        return False
    old_lvl, old_rm, old_sub = prev_loc
    new_lvl, new_rm, new_sub = cur_loc
    old_r, old_c = (old_rm >> 4) & 0xF, old_rm & 0xF
    new_r, new_c = (new_rm >> 4) & 0xF, new_rm & 0xF
    d = direction.upper()
    if d == "N":
        return new_lvl == old_lvl and new_sub == old_sub and new_r == old_r - 1 and new_c == old_c
    if d == "S":
        if old_sub == 1 and new_sub == 0:
            return True  # exiting cave / cellar South doorway
        if old_lvl > 0 and new_lvl == 0:
            return True  # exiting dungeon entrance South back to Overworld
        return new_lvl == old_lvl and new_sub == old_sub and new_r == old_r + 1 and new_c == old_c
    if d == "W":
        return new_lvl == old_lvl and new_sub == old_sub and new_r == old_r and new_c == old_c - 1
    if d == "E":
        return new_lvl == old_lvl and new_sub == old_sub and new_r == old_r and new_c == old_c + 1
    return False


_PUSH_DIR_OFFSET = {
    "N": (-2, 0),
    "S": (2, 0),
    "W": (0, -2),
    "E": (0, 2),
}
_DIR_TO_EXIT_SLOT = {"N": 0, "S": 1, "W": 2, "E": 3}


def _evaluate_end(
    outcome: StepOutcome,
    scenario: Scenario,
    decisions: int,
    decisions_since_damage: int = 0,
    intent: Intent | None = None,
    prev_loc: tuple[int, int, int] | None = None,
    init_grid: np.ndarray | None = None,
    init_exits: np.ndarray | None = None,
) -> tuple[bool, bool, int]:
    """Return ``(terminated, truncated, reason_idx)`` for one stepped environment."""
    end_on = scenario.end_on
    events = outcome.privileged.events
    probe = outcome.privileged.probe
    if outcome.game_over and "death" in end_on:
        return True, False, REASON_DEATH
    if events[EVENT_NAMES.index("triforce_gained")] > 0.5 and "triforce" in end_on:
        return True, False, REASON_TRIFORCE

    exited = events[EVENT_NAMES.index("exited_room")] > 0.5
    if "goal_reached" in end_on and intent is not None:
        cur_loc = (int(probe[10]), int(probe[11]), int(probe[12]))
        if intent.mode == IntentMode.EXIT_EDGE and exited and prev_loc is not None:
            if _exit_matches_direction(prev_loc, cur_loc, intent.direction):
                return True, False, REASON_GOAL_REACHED
        elif intent.mode == IntentMode.GOTO_POINT:
            if exited and prev_loc is not None:
                # Entering a cave, cellar, or dungeon counts as reaching an entrance target
                if cur_loc[2] > prev_loc[2] or cur_loc[0] != prev_loc[0]:
                    return True, False, REASON_GOAL_REACHED
            else:
                lx, ly = float(probe[14]), float(probe[15])
                if ((lx - intent.tx) ** 2 + (ly - intent.ty) ** 2) <= 10.0 ** 2:
                    return True, False, REASON_GOAL_REACHED
                if (
                    events[EVENT_NAMES.index("sword_gained")] > 0.5
                    or events[EVENT_NAMES.index("triforce_gained")] > 0.5
                ):
                    return True, False, REASON_GOAL_REACHED
        elif intent.mode == IntentMode.PUSH_BLOCK and not exited and intent.direction in _PUSH_DIR_OFFSET:
            g = outcome.obs["grid"]
            r0 = max(0, min(GRID_ROWS - 2, ((int(intent.ty) - GAMEPLAY_START_Y) // 8) & ~1))
            c0 = max(0, min(GRID_COLS - 2, (int(intent.tx) // 8) & ~1))
            origin_was_block = True if init_grid is None else bool(np.all(init_grid[r0 : r0 + 2, c0 : c0 + 2] == TILE_BLOCK))
            origin_cleared = origin_was_block and (not bool(np.all(g[r0 : r0 + 2, c0 : c0 + 2] == TILE_BLOCK)))
            if origin_cleared:
                dr, dc = _PUSH_DIR_OFFSET[intent.direction]
                tr0, tc0 = r0 + dr, c0 + dc
                if 0 <= tr0 <= GRID_ROWS - 2 and 0 <= tc0 <= GRID_COLS - 2:
                    was_empty = True if init_grid is None else (not bool(np.all(init_grid[tr0 : tr0 + 2, tc0 : tc0 + 2] == TILE_BLOCK)))
                    if was_empty and bool(np.all(g[tr0 : tr0 + 2, tc0 : tc0 + 2] == TILE_BLOCK)):
                        return True, False, REASON_GOAL_REACHED
                # Check if pushed in a WRONG cardinal direction -> immediate failure!
                for od, (odr, odc) in _PUSH_DIR_OFFSET.items():
                    if od == intent.direction:
                        continue
                    or0, oc0 = r0 + odr, c0 + odc
                    if 0 <= or0 <= GRID_ROWS - 2 and 0 <= oc0 <= GRID_COLS - 2:
                        was_empty = True if init_grid is None else (not bool(np.all(init_grid[or0 : or0 + 2, oc0 : oc0 + 2] == TILE_BLOCK)))
                        if was_empty and bool(np.all(g[or0 : or0 + 2, oc0 : oc0 + 2] == TILE_BLOCK)):
                            return True, False, REASON_EXITED_ROOM
        elif intent.mode == IntentMode.BOMB_POINT and not exited:
            ex = outcome.obs["exits"]
            if intent.direction in _DIR_TO_EXIT_SLOT:
                slot = _DIR_TO_EXIT_SLOT[intent.direction]
                was_open = False if init_exits is None else bool(init_exits[slot, 4] > 0.5)
                if (not was_open) and bool(ex[slot, 4] > 0.5):
                    return True, False, REASON_GOAL_REACHED
            else:
                init_bombed = 0 if init_exits is None else int((init_exits[:4, 4] > 0.5).sum())
                if int((ex[:4, 4] > 0.5).sum()) > init_bombed:
                    return True, False, REASON_GOAL_REACHED
                # General interior/wall bomb target: bomb blast active within 26 px of (tx, ty)
                wpns = outcome.obs["weapons"]
                wmask = outcome.obs["weapon_mask"]
                for wi in range(len(wmask)):
                    if bool(wmask[wi]) and int(round(float(wpns[wi, 0]))) == SPRITE_WPN_BOMB_BLAST:
                        bx = float(wpns[wi, 10]) * 256.0
                        by = float(wpns[wi, 11]) * float(PLAYFIELD_HEIGHT) + float(PLAYFIELD_Y_OFFSET)
                        if ((bx - intent.tx) ** 2 + (by - intent.ty) ** 2) <= 26.0 ** 2:
                            return True, False, REASON_GOAL_REACHED

    if events[EVENT_NAMES.index("room_cleared")] > 0.5 and "room_clear" in end_on:
        return True, False, REASON_ROOM_CLEAR
    if exited and "exited_room" in end_on:
        return True, False, REASON_EXITED_ROOM
    if scenario.max_decisions > 0 and decisions >= scenario.max_decisions:
        return False, True, REASON_TIME_LIMIT
    if scenario.no_damage_decisions > 0 and decisions_since_damage >= scenario.no_damage_decisions:
        return False, True, REASON_NO_DAMAGE
    return False, False, REASON_NONE


def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = obs_list[0].keys()
    return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}


class _LocalSlot:
    """In-process container for one environment inside a worker (or single-process pool)."""

    def __init__(
        self,
        env_index: int,
        seed: int,
        render: bool,
        states_dir: str | None,
        vision_jitter_px: float,
        vision_drop_prob: float,
        record: bool = False,
    ) -> None:
        self.env_index = env_index
        self.session = ZeldaSession(
            seed=seed,
            render=render,
            states_dir=states_dir,
            vision_jitter_px=vision_jitter_px,
            vision_drop_prob=vision_drop_prob,
        )
        self.record = bool(record)
        self.scenario: Scenario | None = None
        self.intent: Intent = Intent.combat()
        self.seed: int = seed
        self.episode_index: int = 0
        self.needs_reset: bool = False
        self.last_obs: dict[str, np.ndarray] | None = None
        self.last_rgb_4f: np.ndarray | None = None
        self.actions: list[list[int]] = []
        self.decisions_since_damage: int = 0
        self.prev_loc: tuple[int, int, int] = (0, 0, 0)
        self.init_grid: np.ndarray | None = None
        self.init_exits: np.ndarray | None = None

    def do_reset(self, scenario: Scenario, seed: int) -> dict[str, Any]:
        self.scenario = scenario
        self.intent = scenario.initial_intent
        self.seed = int(seed)
        self.needs_reset = False
        self.actions = []
        self.decisions_since_damage = 0
        try:
            out = self.session.reset(
                state=scenario.state,
                power_on=scenario.power_on,
                boot_delay=scenario.boot_delay,
                randomize_rng=scenario.randomize_rng,
                ram_overrides=scenario.ram_overrides,
                health_half=scenario.health_half,
                max_containers=scenario.max_containers,
                seed=self.seed,
                intent=self.intent,
            )
            self.last_obs = out.obs
            self.last_rgb_4f = out.rgb_4f
            self.init_grid = out.obs["grid"].copy()
            self.init_exits = out.obs["exits"].copy()
            pr = out.privileged.probe
            self.prev_loc = (int(pr[10]), int(pr[11]), int(pr[12]))
            return {
                "obs": out.obs,
                "events": out.privileged.events,
                "probe": out.privileged.probe,
                "kills_by_type": out.privileged.kills_by_enemy_type,
                "terminated": False,
                "truncated": False,
                "reason": REASON_NONE,
                "reset": True,
                "play_frames": 0,
                "total_frames": 0,
                "decisions": 0,
                "fault": None,
                "rgb_4f": out.rgb_4f,
                "actions": None,
                "signature": None,
            }
        except Exception as exc:
            return self._fault_reply(exc, reset=True)

    def set_intent(self, intent: Intent) -> None:
        self.intent = intent
        if intent.equip_b_item is not None and self.scenario is not None:
            self.session.equip_item(intent.equip_b_item, via_menu=True)

    def do_step(self, move_face: int, use_weapon: int, intent: Intent | None = None) -> dict[str, Any]:
        if intent is not None:
            self.set_intent(intent)
        assert self.scenario is not None, "reset() must be called before step()"
        try:
            if self.record:
                self.actions.append([int(move_face), int(use_weapon)])
            out = self.session.step_15hz(move_face, use_weapon, intent=self.intent)
            self.last_obs = out.obs
            self.last_rgb_4f = out.rgb_4f
            ev = out.privileged.events
            if (
                ev[EVENT_NAMES.index("damage_dealt")] > 0.0
                or ev[EVENT_NAMES.index("damage_taken")] > 0.0
                or ev[EVENT_NAMES.index("exited_room")] > 0.5
            ):
                self.decisions_since_damage = 0
            else:
                self.decisions_since_damage += 1
            term, trunc, reason = _evaluate_end(
                out,
                self.scenario,
                self.session.episode_decisions,
                self.decisions_since_damage,
                intent=self.intent,
                prev_loc=self.prev_loc,
                init_grid=self.init_grid,
                init_exits=self.init_exits,
            )
            pr = out.privileged.probe
            self.prev_loc = (int(pr[10]), int(pr[11]), int(pr[12]))
            rec_actions: list[list[int]] | None = None
            sig: str | None = None
            if term or trunc:
                self.needs_reset = True
                if self.record:
                    rec_actions = list(self.actions)
                    sig = state_signature(
                        self.session.game.ram(),
                        self.session.episode_play_frames,
                        self.session.episode_decisions,
                    )
            return {
                "obs": out.obs,
                "events": out.privileged.events,
                "probe": out.privileged.probe,
                "kills_by_type": out.privileged.kills_by_enemy_type,
                "terminated": term,
                "truncated": trunc,
                "reason": reason,
                "reset": False,
                "play_frames": self.session.episode_play_frames,
                "total_frames": self.session.episode_total_frames,
                "decisions": self.session.episode_decisions,
                "fault": None,
                "rgb_4f": out.rgb_4f,
                "actions": rec_actions,
                "signature": sig,
            }
        except Exception as exc:
            self.needs_reset = True
            return self._fault_reply(exc, reset=False)

    def snapshot_recording(self) -> tuple[list[list[int]], str, int, int, int]:
        sig = state_signature(
            self.session.game.ram(),
            self.session.episode_play_frames,
            self.session.episode_decisions,
        )
        return (
            list(self.actions),
            sig,
            self.session.episode_play_frames,
            self.session.episode_total_frames,
            self.session.episode_decisions,
        )

    def _fault_reply(self, exc: Exception, reset: bool) -> dict[str, Any]:
        obs = self.last_obs
        if obs is None:
            space = zobs_v1_gym_space()
            obs = {k: np.zeros(s.shape, dtype=s.dtype) for k, s in space.spaces.items()}
        return {
            "obs": obs,
            "events": np.zeros(len(EVENT_NAMES), dtype=np.float32),
            "probe": np.zeros(len(PROBE_NAMES), dtype=np.float32),
            "kills_by_type": {},
            "terminated": True,
            "truncated": False,
            "reason": REASON_FAULT,
            "reset": reset,
            "play_frames": self.session.episode_play_frames,
            "total_frames": self.session.episode_total_frames,
            "decisions": self.session.episode_decisions,
            "fault": {"type": type(exc).__name__, "message": str(exc), "trace": traceback.format_exc()},
            "rgb_4f": None,
            "actions": list(self.actions) if self.record else None,
            "signature": None,
        }


def _worker_main(
    conn: Connection,
    env_indices: list[int],
    seeds: list[int],
    render: bool,
    states_dir: str | None,
    vision_jitter_px: float,
    vision_drop_prob: float,
    record: bool,
) -> None:
    slots: list[_LocalSlot] = [
        _LocalSlot(idx, sd, render, states_dir, vision_jitter_px, vision_drop_prob, record=record)
        for idx, sd in zip(env_indices, seeds)
    ]
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                conn.send("ok")
                break
            if cmd == "reset":
                # payload: list[(scenario, seed)]
                replies = [slot.do_reset(sc, sd) for slot, (sc, sd) in zip(slots, payload)]
                conn.send(replies)
            elif cmd == "step":
                # payload: list[(mode, data)] where mode == "reset" or "step"
                replies = []
                for slot, (mode, data) in zip(slots, payload):
                    if mode == "reset":
                        sc, sd = data
                        replies.append(slot.do_reset(sc, sd))
                    else:
                        mv, wp, intent = data
                        replies.append(slot.do_step(mv, wp, intent))
                conn.send(replies)
            elif cmd == "set_intents":
                for slot, intent in zip(slots, payload):
                    if intent is not None:
                        slot.set_intent(intent)
                conn.send("ok")
            elif cmd == "snapshot_recording":
                local_idx = int(payload)
                conn.send(slots[local_idx].snapshot_recording())
    finally:
        conn.close()


class LozVecEnv(gym.vector.VectorEnv):
    """Vectorized 15 Hz NES Zelda 1 harness over ``triforce._native.Game``.

    Uses an in-process backend when ``workers <= 1`` and a ``spawn`` worker pool
    when ``workers > 1`` (capped at ``workers <= 14`` by default for 7950X3D headroom).
    """

    def __init__(
        self,
        num_envs: int,
        task: Task | None = None,
        *,
        workers: int = 1,
        autoreset_mode: AutoresetMode = AutoresetMode.NEXT_STEP,
        render: bool = False,
        record: bool = False,
        states_dir: str | None = None,
        vision_jitter_px: float = 0.0,
        vision_drop_prob: float = 0.0,
        seed: int = 0,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if workers < 0:
            raise ValueError(f"workers must be >= 0, got {workers}")
        self.num_envs = int(num_envs)
        self.task = task if task is not None else Task()
        self.workers = min(int(workers), self.num_envs)
        self.autoreset_mode = autoreset_mode
        self.render_frames = bool(render)
        self.record = bool(record)
        self.states_dir = states_dir
        self.vision_jitter_px = float(vision_jitter_px)
        self.vision_drop_prob = float(vision_drop_prob)

        self.single_observation_space = zobs_v1_gym_space()
        self.single_action_space = gym.spaces.MultiDiscrete(np.array(ACTION_NVEC, dtype=np.int64))
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self.metadata = {"autoreset_mode": self.autoreset_mode}

        self._rng = np.random.default_rng(seed)
        self._episode_counts = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_scenarios: list[Scenario | None] = [None] * self.num_envs
        self._ep_seeds = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_events = np.zeros((self.num_envs, len(EVENT_NAMES)), dtype=np.float64)
        self._ep_kills_by_type: list[dict[int, int]] = [{} for _ in range(self.num_envs)]
        self._needs_autoreset = np.zeros(self.num_envs, dtype=np.bool_)
        self._pending_intents: list[Intent | None] = [None] * self.num_envs
        self._last_transcripts: list[dict[str, Any] | None] = [None] * self.num_envs
        self._closed = False

        # Partition envs across workers
        self._local_slots: list[_LocalSlot] | None = None
        self._procs: list[mp.Process] = []
        self._conns: list[Connection] = []
        self._partitions: list[list[int]] = []

        init_seeds = [int(self._rng.integers(0, 2**31 - 1)) for _ in range(self.num_envs)]
        if self.workers <= 1:
            self._local_slots = [
                _LocalSlot(
                    i,
                    init_seeds[i],
                    self.render_frames,
                    self.states_dir,
                    self.vision_jitter_px,
                    self.vision_drop_prob,
                    record=self.record,
                )
                for i in range(self.num_envs)
            ]
        else:
            ctx = mp.get_context("spawn")
            for w in range(self.workers):
                part = list(range(w, self.num_envs, self.workers))
                self._partitions.append(part)
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                p = ctx.Process(
                    target=_worker_main,
                    args=(
                        child_conn,
                        part,
                        [init_seeds[i] for i in part],
                        self.render_frames,
                        self.states_dir,
                        self.vision_jitter_px,
                        self.vision_drop_prob,
                        self.record,
                    ),
                    daemon=True,
                )
                p.start()
                child_conn.close()
                self._procs.append(p)
                self._conns.append(parent_conn)

    def set_intents(self, intents: Sequence[Intent | None]) -> None:
        if len(intents) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} intents, got {len(intents)}")
        self._pending_intents = list(intents)
        if self._local_slots is not None:
            for slot, intent in zip(self._local_slots, intents):
                if intent is not None:
                    slot.set_intent(intent)
        else:
            for conn, part in zip(self._conns, self._partitions):
                conn.send(("set_intents", [intents[i] for i in part]))
            for conn in self._conns:
                conn.recv()

    def _next_scenario(self, env_idx: int, override: Scenario | None = None) -> tuple[Scenario, int]:
        ep_idx = int(self._episode_counts[env_idx])
        self._episode_counts[env_idx] += 1
        sc = override if override is not None else self.task.scenario(self._rng, env_idx, ep_idx)
        sd = int(self._rng.integers(0, 2**31 - 1))
        self._ep_scenarios[env_idx] = sc
        self._ep_seeds[env_idx] = sd
        self._ep_rewards[env_idx] = 0.0
        self._ep_events[env_idx] = 0.0
        self._ep_kills_by_type[env_idx] = {}
        self._needs_autoreset[env_idx] = False
        return sc, sd

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        override_sc = options.get("scenario") if options else None
        pairs = [self._next_scenario(i, override=override_sc) for i in range(self.num_envs)]

        if self._local_slots is not None:
            replies = [slot.do_reset(sc, sd) for slot, (sc, sd) in zip(self._local_slots, pairs)]
        else:
            for conn, part in zip(self._conns, self._partitions):
                conn.send(("reset", [pairs[i] for i in part]))
            replies = [None] * self.num_envs
            for conn, part in zip(self._conns, self._partitions):
                part_replies = conn.recv()
                for idx, rep in zip(part, part_replies):
                    replies[idx] = rep

        obs = _stack_obs([r["obs"] for r in replies])
        probe = np.stack([r["probe"] for r in replies], axis=0)
        info: dict[str, Any] = {
            "probe": probe,
            "seed": self._ep_seeds.copy(),
            "scenario": [sc.to_dict() if sc is not None else {} for sc in self._ep_scenarios],
        }
        if self.render_frames:
            info["rgb_4f"] = np.stack([r["rgb_4f"] for r in replies], axis=0)
        return obs, info

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act = np.asarray(actions, dtype=np.int64)
        if act.shape != (self.num_envs, 2):
            raise ValueError(f"Expected actions shape {(self.num_envs, 2)}, got {act.shape}")

        work: list[tuple[str, Any]] = []
        for i in range(self.num_envs):
            if self.autoreset_mode == AutoresetMode.NEXT_STEP and self._needs_autoreset[i]:
                work.append(("reset", self._next_scenario(i)))
            else:
                intent = self._pending_intents[i]
                self._pending_intents[i] = None
                work.append(("step", (int(act[i, 0]), int(act[i, 1]), intent)))

        if self._local_slots is not None:
            replies = []
            for slot, (mode, data) in zip(self._local_slots, work):
                if mode == "reset":
                    replies.append(slot.do_reset(*data))
                else:
                    replies.append(slot.do_step(*data))
        else:
            for conn, part in zip(self._conns, self._partitions):
                conn.send(("step", [work[i] for i in part]))
            replies = [None] * self.num_envs
            for conn, part in zip(self._conns, self._partitions):
                part_replies = conn.recv()
                for idx, rep in zip(part, part_replies):
                    replies[idx] = rep

        obs = _stack_obs([r["obs"] for r in replies])
        events_arr = np.stack([r["events"] for r in replies], axis=0)
        probe_arr = np.stack([r["probe"] for r in replies], axis=0)
        terminated = np.array([r["terminated"] for r in replies], dtype=np.bool_)
        truncated = np.array([r["truncated"] for r in replies], dtype=np.bool_)
        reason = np.array([r["reason"] for r in replies], dtype=np.uint8)
        reset_mask = np.array([r["reset"] for r in replies], dtype=np.bool_)

        step_data = StepData(
            events=Columns(events_arr, EVENT_NAMES),
            probe=Columns(probe_arr, PROBE_NAMES),
            terminated=terminated,
            truncated=truncated,
            reason=reason,
            reset=reset_mask,
        )
        raw_reward = self.task.reward(step_data)
        if np.ndim(raw_reward) == 0:
            rewards = np.full(self.num_envs, float(raw_reward), dtype=np.float32)
        else:
            rewards = np.asarray(raw_reward, dtype=np.float32).copy()
        rewards[reset_mask] = 0.0

        results: list[EpisodeResult | None] = [None] * self.num_envs
        has_result = np.zeros(self.num_envs, dtype=np.bool_)

        for i, rep in enumerate(replies):
            if not reset_mask[i]:
                self._ep_rewards[i] += float(rewards[i])
                self._ep_events[i] += events_arr[i]
                for eid, cnt in rep["kills_by_type"].items():
                    self._ep_kills_by_type[i][eid] = self._ep_kills_by_type[i].get(eid, 0) + cnt

            if terminated[i] or truncated[i]:
                self._needs_autoreset[i] = True
                sc = self._ep_scenarios[i]
                ep_res = EpisodeResult(
                    env_index=i,
                    episode_index=int(self._episode_counts[i]) - 1,
                    scenario=sc.to_dict() if sc is not None else {},
                    seed=int(self._ep_seeds[i]),
                    reason=REASONS[int(reason[i])],
                    terminated=bool(terminated[i]),
                    truncated=bool(truncated[i]),
                    play_frames=int(rep["play_frames"]),
                    total_frames=int(rep["total_frames"]),
                    decisions=int(rep["decisions"]),
                    total_reward=float(self._ep_rewards[i]),
                    events={n: float(v) for n, v in zip(EVENT_NAMES, self._ep_events[i])},
                    kills_by_enemy_type=dict(self._ep_kills_by_type[i]),
                    fault=rep["fault"],
                )
                verdict = self.task.success(ep_res)
                if verdict is not None:
                    ep_res = EpisodeResult(**{**ep_res.__dict__, "success": verdict})
                self.task.on_episode_end(ep_res)
                results[i] = ep_res
                has_result[i] = True
                if self.record and sc is not None and rep.get("actions") is not None:
                    from .replay import build_transcript

                    self._last_transcripts[i] = build_transcript(
                        scenario=sc,
                        seed=int(self._ep_seeds[i]),
                        actions=rep["actions"],
                        result={
                            "reason": ep_res.reason,
                            "terminated": ep_res.terminated,
                            "truncated": ep_res.truncated,
                            "play_frames": ep_res.play_frames,
                            "total_frames": ep_res.total_frames,
                            "decisions": ep_res.decisions,
                            "total_reward": ep_res.total_reward,
                            "events": ep_res.events,
                            "success": ep_res.success,
                        },
                        signature=str(rep.get("signature") or ""),
                    )

        info: dict[str, Any] = {
            "events": events_arr,
            "probe": probe_arr,
            "reason": reason,
            "reset": reset_mask,
            "result": np.array(results, dtype=object),
            "_result": has_result,
        }
        if self.render_frames:
            info["rgb_4f"] = np.stack([r["rgb_4f"] for r in replies], axis=0)
        return obs, rewards, terminated, truncated, info

    def transcript(
        self,
        env_index: int = 0,
        *,
        policy_name: str | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the last finished (or currently running) episode transcript for ``env_index``."""
        if not self.record:
            raise RuntimeError("Recording is disabled; construct LozVecEnv/LozEnv with record=True.")
        from .replay import build_transcript

        t = self._last_transcripts[env_index]
        if t is None:
            sc = self._ep_scenarios[env_index]
            if sc is None:
                raise RuntimeError("reset() must be called before transcript()")
            if self._local_slots is not None:
                actions, sig, play_f, total_f, decs = self._local_slots[env_index].snapshot_recording()
            else:
                w_idx = env_index % self.workers
                local_idx = self._partitions[w_idx].index(env_index)
                self._conns[w_idx].send(("snapshot_recording", local_idx))
                actions, sig, play_f, total_f, decs = self._conns[w_idx].recv()
            t = build_transcript(
                scenario=sc,
                seed=int(self._ep_seeds[env_index]),
                actions=actions,
                result={
                    "reason": "running",
                    "terminated": False,
                    "truncated": False,
                    "play_frames": play_f,
                    "total_frames": total_f,
                    "decisions": decs,
                    "total_reward": float(self._ep_rewards[env_index]),
                    "events": {n: float(v) for n, v in zip(EVENT_NAMES, self._ep_events[env_index])},
                    "success": None,
                },
                signature=sig,
            )
        else:
            t = dict(t)
        if policy_name is not None:
            t["policy"] = str(policy_name)
        if telemetry is not None:
            t["telemetry"] = dict(telemetry)
        return t

    def save_transcript(
        self,
        env_index: int,
        path: str | os.PathLike[str],
        *,
        policy_name: str | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> Path:
        from .replay import save_transcript as _save

        return _save(self.transcript(env_index, policy_name=policy_name, telemetry=telemetry), path)

    def describe(self) -> dict[str, Any]:
        return {
            "num_envs": self.num_envs,
            "workers": self.workers,
            "action_nvec": list(ACTION_NVEC),
            "event_names": list(EVENT_NAMES),
            "probe_names": list(PROBE_NAMES),
            "task": self.task.describe(),
        }

    def close(self, **kwargs: Any) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.recv()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        self._conns.clear()
        self._procs.clear()
