"""Task interface mirroring ``bota_harness.task`` for Zelda 1 RL tasks & rewards."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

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


@dataclass(frozen=True)
class RewardConfig:
    """Reward-v2 weights for Zelda 1 single-room combat tasks (full M30 failure-cost symmetry).

    Key invariants (``triforce`` M30 + Entry 5 passive-dodge discovery):
      - ``exited_room_penalty``, ``timeout_penalty``, and ``no_damage_penalty`` are all >= death cost
        so fleeing out an open doorway or passively dodging until truncation never outscores fighting.
    """

    gamma: float = 0.996
    hp_potential_scale: float = 3.0
    damage_taken_penalty: float = 0.55
    bubble_touch_penalty: float = 0.35
    bomb_wasted_penalty: float = 0.25
    step_penalty: float = 0.002
    clear_bonus: float = 4.0
    clear_hp_bonus: float = 2.0
    exited_room_penalty: float = 6.5
    death_penalty: float = 4.5
    timeout_penalty: float = 5.5
    no_damage_penalty: float = 5.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProbabilisticSelector:
    """Recency-decayed adaptive difficulty sampler ported from ``triforce`` (``start_states.rs``).

    - Runs a shuffled warm-up so every key is drawn once before adaptive weighting activates.
    - Tracks recency-decayed mean badness (a *rate*, not a count, so high-turnover rooms never
      monopolize draws): ``term = (1.0 if success else failure_weight) * (damage_weight if damaged else 1.0)``.
    - Mixes adaptive weights with a ``uniform_floor`` (15%) over ``base_priors`` to prevent
      catastrophic forgetting on mastered rooms.
    """

    DECAY_FACTOR: float = 0.9
    FAILURE_WEIGHT: float = 2.0
    DAMAGE_WEIGHT: float = 1.5
    UNIFORM_FLOOR: float = 0.15

    def __init__(
        self,
        keys: Sequence[str],
        *,
        base_priors: Sequence[float] | None = None,
        decay_factor: float = DECAY_FACTOR,
        failure_weight: float = FAILURE_WEIGHT,
        damage_weight: float = DAMAGE_WEIGHT,
        uniform_floor: float = UNIFORM_FLOOR,
    ) -> None:
        if not keys:
            raise ValueError("ProbabilisticSelector requires at least one key")
        self.keys: tuple[str, ...] = tuple(keys)
        self._index: dict[str, int] = {k: i for i, k in enumerate(self.keys)}
        n = len(self.keys)
        if base_priors is None:
            priors = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            priors = np.asarray(base_priors, dtype=np.float64)
            if len(priors) != n or priors.sum() <= 0.0:
                raise ValueError("base_priors must match keys length and sum to > 0")
            priors = priors / priors.sum()
        self._base_priors = priors
        self.decay_factor = float(decay_factor)
        self.failure_weight = float(failure_weight)
        self.damage_weight = float(damage_weight)
        self.uniform_floor = float(uniform_floor)

        self._badness = np.zeros(n, dtype=np.float64)
        self._mass = np.zeros(n, dtype=np.float64)
        self._last = np.zeros(n, dtype=np.int64)
        self._seen = np.zeros(n, dtype=np.bool_)
        self._undrawn: list[int] = list(range(n))
        self._clock: int = 0

    def next(self, rng: np.random.Generator) -> str:
        if not bool(self._seen.all()) and self._undrawn:
            pick_pos = int(rng.integers(0, len(self._undrawn)))
            idx = self._undrawn.pop(pick_pos)
            return self.keys[idx]

        probs = self.probabilities()
        idx = int(rng.choice(len(self.keys), p=probs))
        return self.keys[idx]

    def record(self, key: str, *, success: bool, health_lost: bool) -> None:
        idx = self._index.get(key)
        if idx is None:
            return
        self._clock += 1
        age = self._clock - int(self._last[idx])
        decay = 0.0 if age > 10_000 else (self.decay_factor ** age)
        term = 1.0 if success else self.failure_weight
        if health_lost:
            term *= self.damage_weight
        self._badness[idx] = self._badness[idx] * decay + term
        self._mass[idx] = self._mass[idx] * decay + 1.0
        self._last[idx] = self._clock
        self._seen[idx] = True

    def badness_weights(self) -> np.ndarray:
        return np.where(self._seen & (self._mass > 0.0), self._badness / np.maximum(self._mass, 1e-12), 0.0)

    def probabilities(self) -> np.ndarray:
        raw = self._base_priors * self.badness_weights()
        total = float(raw.sum())
        if total <= 0.0:
            return self._base_priors.copy()
        probs = self.uniform_floor * self._base_priors + (1.0 - self.uniform_floor) * (raw / total)
        return probs / probs.sum()

    def top_weights(self, k: int = 5) -> list[tuple[str, float, float]]:
        """Return top-k ``(key, badness, sample_prob)`` sorted by sampling probability."""
        b = self.badness_weights()
        p = self.probabilities()
        order = np.argsort(-p)[:k]
        return [(self.keys[int(i)], float(b[int(i)]), float(p[int(i)])) for i in order]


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

    def on_episode_end(self, episode: EpisodeResult) -> None:
        """Optional hook called by ``LozVecEnv`` whenever an episode completes."""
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


class CombatTaskBase(Task):
    """Shared M30-safe Vision-parity combat reward shaping (Ng et al. potential + terminal ordering)."""

    def __init__(self, *, reward_cfg: RewardConfig | None = None, gamma: float | None = None) -> None:
        if reward_cfg is not None:
            self.reward_cfg = reward_cfg
        elif gamma is not None:
            self.reward_cfg = RewardConfig(gamma=float(gamma))
        else:
            self.reward_cfg = RewardConfig()
        self._prev_phi: np.ndarray | None = None

    def reward(self, step: StepData) -> np.ndarray:
        rc = self.reward_cfg
        n = len(step.terminated)
        if self._prev_phi is None or len(self._prev_phi) != n:
            self._prev_phi = np.zeros(n, dtype=np.float32)

        eff_hp = step.probe.effective_enemy_hp
        init_hp = np.maximum(step.probe.initial_effective_hp, 1.0)
        phi = np.clip(1.0 - eff_hp / init_hp, 0.0, 1.0).astype(np.float32)

        # Ng et al. potential shaping: scale * (gamma * phi(s') - phi(s))
        r = (rc.hp_potential_scale * (rc.gamma * phi - self._prev_phi)).astype(np.float32)

        # Zero out potential delta on reset or room exit
        no_shaping = step.reset | (step.events.exited_room > 0.5)
        r = np.where(no_shaping, 0.0, r)

        # Damage, Bubble touch, wasted bomb, time pressure
        r -= rc.damage_taken_penalty * step.events.damage_taken
        r -= rc.bubble_touch_penalty * step.events.bubble_touched
        r -= rc.bomb_wasted_penalty * step.events.bombs_wasted
        r -= rc.step_penalty

        # Terminal bonuses / penalties
        hp_ratio = step.probe.health_half / np.maximum(step.probe.max_health_half, 1.0)
        cleared = step.ended("room_clear")
        r += np.where(cleared, rc.clear_bonus + rc.clear_hp_bonus * hp_ratio, 0.0)
        r -= np.where(step.ended("exited_room"), rc.exited_room_penalty, 0.0)
        r -= np.where(step.ended("death"), rc.death_penalty, 0.0)
        if rc.timeout_penalty != 0.0:
            r -= np.where(step.ended("time_limit"), rc.timeout_penalty, 0.0)
        if rc.no_damage_penalty != 0.0:
            r -= np.where(step.ended("no_damage"), rc.no_damage_penalty, 0.0)

        r = np.where(step.reset, 0.0, r)
        self._prev_phi = np.where(step.reset | step.terminated | step.truncated, 0.0, phi)
        return r

    def success(self, episode: EpisodeResult) -> bool:
        return episode.reason == "room_clear"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "reward": self.reward_cfg.to_dict(),
        }


class Stage0aTask(CombatTaskBase):
    """Focused Stage 0a melee convergence task (single room or small room pair)."""

    name = "stage0a_stalfos"
    version = 1

    def __init__(
        self,
        *,
        name: str = "stage0a_stalfos",
        states: Sequence[str] = ("1_53s_0",),
        health_half: int | None = 4,
        max_containers: int = 3,
        max_decisions: int = 450,
        no_damage_decisions: int = 0,
        ram_overrides: Mapping[str, int] | None = None,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.name = str(name)
        self.states = tuple(states)
        if not self.states:
            raise ValueError("Stage0aTask requires at least one start state")
        self.health_half = health_half
        self.max_containers = int(max_containers)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)
        self.ram_overrides = dict(
            ram_overrides
            if ram_overrides is not None
            else {"sword": 1, "bombs": 0, "regular_boomerang": 0, "magic_boomerang": 0}
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        st_name = self.states[int(rng.integers(0, len(self.states)))]
        if self.health_half is None:
            hp_half, max_c, overrides = sample_goal0_loadout(rng)
        else:
            hp_half = int(self.health_half)
            max_c = self.max_containers
            overrides = dict(self.ram_overrides)
        return Scenario(
            name=f"{self.name}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            archetype="stage0a",
            primary_enemy="stalfos" if st_name.startswith(("1_53", "1_63", "1_33")) else "red_goriya",
        )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "states": list(self.states),
            "health_half": self.health_half,
            "max_containers": self.max_containers,
            "max_decisions": self.max_decisions,
            "no_damage_decisions": self.no_damage_decisions,
        })
        return base


class Goal0CombatTask(CombatTaskBase):
    """Goal 0 Overworld + Level 1-3 stratified combat task with M30-safe combat rewards.

    - Zero radial proximity penalties (preserves 16 px Wooden Sword melee).
    - Potential-based ``effective_enemy_hp`` shaping (Zol = 3.0 split accounting).
    - Mode-invariant terminal ordering: Hitless Win (+6.0) > 0.5-HP Win (+4.3) > Timeout (-3.0) > Death (-4.5) >= Exited (-6.5).
    - Privileged ``-0.35`` Bubble-touch penalty and ``-0.25`` wasted-bomb penalty.
    """

    name = "goal0_l1_l3_combat"
    version = 3

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        buckets: dict[str, tuple[float, tuple[tuple[str, str], ...]]] | None = None,
        max_decisions: int = 900,
        no_damage_decisions: int = 0,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)
        self.adaptive = bool(adaptive)
        self._bucket_cfg = buckets if buckets is not None else GOAL0_BUCKETS
        self._resolved: list[tuple[str, float, list[tuple[str, str]]]] = []
        # Room-level catalog for adaptive difficulty sampling: key -> (bucket_name, enemy_label, states_list)
        self._rooms: dict[str, tuple[str, str, list[str]]] = {}
        room_keys: list[str] = []
        room_priors: list[float] = []

        for bname, (weight, entries) in self._bucket_cfg.items():
            bucket_rooms: list[tuple[str, str, list[str]]] = []
            bucket_states: list[tuple[str, str]] = []
            for prefix, enemy_label in entries:
                discovered = discover_states_for_prefix(prefix, states_dir=states_dir)
                if discovered:
                    rkey = f"{bname}:{prefix}"
                    bucket_rooms.append((rkey, enemy_label, discovered))
                    for st in discovered:
                        bucket_states.append((st, enemy_label))
            if bucket_states:
                self._resolved.append((bname, float(weight), bucket_states))
                per_room_w = float(weight) / len(bucket_rooms)
                for rkey, enemy_label, discovered in bucket_rooms:
                    self._rooms[rkey] = (bname, enemy_label, discovered)
                    room_keys.append(rkey)
                    room_priors.append(per_room_w)

        total_w = sum(w for _, w, _ in self._resolved)
        self._probs = np.array([w / total_w for _, w, _ in self._resolved], dtype=np.float64)
        self.selector: ProbabilisticSelector | None = (
            ProbabilisticSelector(room_keys, base_priors=room_priors) if self.adaptive and room_keys else None
        )
        # Fast lookup from scenario.name ("<bname>:<state>") back to room key ("<bname>:<prefix>")
        self._state_to_room_key: dict[str, str] = {}
        for rkey, (bname, _, discovered) in self._rooms.items():
            for st in discovered:
                self._state_to_room_key[f"{bname}:{st}"] = rkey

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            rkey = self.selector.next(rng)
            bname, enemy_label, discovered = self._rooms[rkey]
            st_name = discovered[int(rng.integers(0, len(discovered)))]
        else:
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
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            archetype=bname,
            primary_enemy=enemy_label,
        )

    def on_episode_end(self, episode: EpisodeResult) -> None:
        if self.selector is None:
            return
        sc_name = str(episode.scenario.get("name", ""))
        rkey = self._state_to_room_key.get(sc_name)
        if rkey is None:
            return
        self.selector.record(
            rkey,
            success=bool(episode.success),
            health_lost=float(episode.events.get("damage_taken", 0.0)) > 0.0,
        )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "adaptive": self.adaptive,
            "num_rooms": len(self._rooms),
            "max_decisions": self.max_decisions,
            "no_damage_decisions": self.no_damage_decisions,
        })
        return base


def make_task(
    name: str,
    *,
    reward_cfg: RewardConfig | None = None,
    **kwargs: Any,
) -> CombatTaskBase:
    """Factory for built-in Zelda 1 training & evaluation tasks."""
    key = name.strip().lower()
    if key in ("stage0a", "stage0a_stalfos", "stalfos"):
        return Stage0aTask(name="stage0a_stalfos", states=("1_53s_0",), reward_cfg=reward_cfg, **kwargs)
    if key in ("stage0a_goriya", "goriya"):
        return Stage0aTask(name="stage0a_goriya", states=("1_44w_0",), reward_cfg=reward_cfg, **kwargs)
    if key in ("stage0a_stalfos_goriya", "stalfos_goriya"):
        return Stage0aTask(
            name="stage0a_stalfos_goriya",
            states=("1_53s_0", "1_44w_0"),
            reward_cfg=reward_cfg,
            **kwargs,
        )
    if key in ("goal0", "goal0_l1_l3_combat"):
        return Goal0CombatTask(reward_cfg=reward_cfg, **kwargs)
    raise ValueError(
        f"Unknown task {name!r}; expected one of: stage0a_stalfos, stage0a_goriya, stage0a_stalfos_goriya, goal0"
    )
