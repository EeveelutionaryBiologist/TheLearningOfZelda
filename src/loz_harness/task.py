"""Task interface mirroring ``bota_harness.task`` for Zelda 1 RL tasks & rewards."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .constants import REASONS
from .obs import EVENT_NAMES, PROBE_NAMES
from .scenario import (
    GOAL0_BUCKETS,
    Scenario,
    discover_states_for_prefix,
    goal0_sanity_scenario,
    sample_goal0_loadout,
)


class Columns:
    """A ``(num_envs, n)`` array with named column access (``cols.kills``, ``cols["kills"]``)."""

    __slots__ = ("array", "names", "_index")

    def __init__(self, array: np.ndarray, names: Sequence[str]):
        self.array = array
        self.names = tuple(names)
        self._index = {n: i for i, n in enumerate(self.names)}

    def __getitem__(self, name: str) -> np.ndarray:
        return self.array[:, self._index[name]]

    def __getattr__(self, name: str) -> np.ndarray:
        try:
            return self.array[:, self._index[name]]
        except KeyError:
            raise AttributeError(f"no column {name!r}; columns: {', '.join(self.names)}") from None

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def row(self, i: int) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.array[i])}


class StepData:
    """Privileged step batch visible to ``Task.reward()`` (never passed to the policy)."""

    __slots__ = ("events", "probe", "terminated", "truncated", "reason", "reset")

    def __init__(
        self,
        events: Columns,
        probe: Columns,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
        reset: np.ndarray,
    ):
        self.events = events
        self.probe = probe
        self.terminated = terminated
        self.truncated = truncated
        self.reason = reason
        self.reset = reset

    def ended(self, reason: str) -> np.ndarray:
        return self.reason == REASONS.index(reason)


@dataclass(frozen=True)
class EpisodeResult:
    """Summary of a finished episode reported in ``info["result"]``."""

    env_index: int
    episode_index: int
    scenario: dict[str, Any]
    seed: int
    reason: str
    terminated: bool
    truncated: bool
    play_frames: int
    total_frames: int
    decisions: int
    total_reward: float
    events: dict[str, float]
    kills_by_enemy_type: dict[int, int]
    fault: dict[str, Any] | None = None
    success: bool | None = None


class Task:
    """Base task interface (neutral default: Stage 0a Stalfos room, zero reward)."""

    name = "neutral"
    version: int | str = 1

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        return goal0_sanity_scenario()

    def reward(self, step: StepData) -> np.ndarray | float:
        return 0.0

    def success(self, episode: EpisodeResult) -> bool | None:
        return None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version}


class ScenarioTask(Task):
    """Fixed scenario wrapper (zero reward; success = ``room_clear`` or ``triforce``)."""

    name = "scenario"

    def __init__(self, scenario: Scenario):
        self._scenario = scenario

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        return self._scenario

    def success(self, episode: EpisodeResult) -> bool:
        return episode.reason in ("room_clear", "triforce", "goal_reached")


class Goal0CombatTask(Task):
    """Goal 0 Overworld + Level 1-3 stratified combat task with ``TotA`` Reward-v5 invariants.

    - Zero radial proximity penalties (preserves 16 px Wooden Sword melee).
    - Potential-based ``effective_enemy_hp`` shaping (Zol = 3.0 split accounting).
    - Mode-invariant terminal ordering: Hitless Win (+6.0) > 0.5-HP Win (+3.2) > Timeout (-3.0) > Death (-4.5).
    - Privileged ``-0.35`` Bubble-touch penalty and ``-0.25`` wasted-bomb penalty.
    """

    name = "goal0_l1_l3_combat"
    version = 1

    def __init__(
        self,
        *,
        gamma: float = 0.996,
        states_dir: Path | None = None,
        buckets: dict[str, tuple[float, tuple[tuple[str, str], ...]]] | None = None,
        max_decisions: int = 900,
    ) -> None:
        self.gamma = float(gamma)
        self.max_decisions = int(max_decisions)
        self._bucket_cfg = buckets if buckets is not None else GOAL0_BUCKETS
        self._resolved: list[tuple[str, float, list[tuple[str, str]]]] = []
        for bname, (weight, entries) in self._bucket_cfg.items():
            states: list[tuple[str, str]] = []
            for prefix, enemy_label in entries:
                for st in discover_states_for_prefix(prefix, states_dir=states_dir):
                    states.append((st, enemy_label))
            if states:
                self._resolved.append((bname, float(weight), states))
        total_w = sum(w for _, w, _ in self._resolved)
        self._probs = np.array([w / total_w for _, w, _ in self._resolved], dtype=np.float64)
        self._prev_phi: np.ndarray | None = None

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        b_idx = int(rng.choice(len(self._resolved), p=self._probs))
        bname, _, states = self._resolved[b_idx]
        st_name, enemy_label = states[int(rng.integers(0, len(states)))]
        hp_half, max_c, overrides = sample_goal0_loadout(rng)
        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            end_on=("death", "room_clear", "exited_room"),
            archetype=bname,
            primary_enemy=enemy_label,
        )

    def reward(self, step: StepData) -> np.ndarray:
        n = len(step.terminated)
        if self._prev_phi is None or len(self._prev_phi) != n:
            self._prev_phi = np.zeros(n, dtype=np.float32)

        eff_hp = step.probe.effective_enemy_hp
        init_hp = np.maximum(step.probe.initial_effective_hp, 1.0)
        phi = np.clip(1.0 - eff_hp / init_hp, 0.0, 1.0).astype(np.float32)

        # Ng et al. potential shaping: gamma * phi(s') - phi(s)
        r = (self.gamma * phi - self._prev_phi).astype(np.float32)

        # Zero out potential delta on reset or room exit
        no_shaping = step.reset | (step.events.exited_room > 0.5)
        r = np.where(no_shaping, 0.0, r)

        # Damage, Bubble touch, wasted bomb, time pressure
        r -= 0.55 * step.events.damage_taken
        r -= 0.35 * step.events.bubble_touched
        r -= 0.25 * step.events.bombs_wasted
        r -= 0.0015

        # Terminal bonuses / penalties
        hp_ratio = step.probe.health_half / np.maximum(step.probe.max_health_half, 1.0)
        cleared = step.ended("room_clear")
        r += np.where(cleared, 3.0 + 1.8 * hp_ratio, 0.0)
        r -= np.where(step.ended("exited_room"), 2.5, 0.0)
        r -= np.where(step.ended("death"), 4.5, 0.0)
        r -= np.where(step.ended("time_limit"), 3.0, 0.0)

        r = np.where(step.reset, 0.0, r)
        self._prev_phi = np.where(step.reset | step.terminated | step.truncated, 0.0, phi)
        return r

    def success(self, episode: EpisodeResult) -> bool:
        return episode.reason == "room_clear"
