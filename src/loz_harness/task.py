"""Task interface mirroring ``bota_harness.task`` for Zelda 1 RL tasks & rewards."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .constants import (
    GAMEPLAY_START_Y,
    GRID_COLS,
    GRID_ROWS,
    REASONS,
    TILE_STAIRS_CAVE,
    TILE_WALKABLE,
)
from .grid import compute_goal_grid
from .intent import Intent
from .obs import EVENT_NAMES, PROBE_NAMES
from .scenario import (
    GOAL0_BUCKETS,
    L1_COMBAT_BUCKETS,
    L2_L3_COMBAT_BUCKETS,
    Scenario,
    discover_states_for_prefix,
    goal0_sanity_scenario,
    sample_goal0_loadout,
    sample_l1_combat_loadout,
    sample_l2_l3_combat_loadout,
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
    nav_potential_scale: float = 4.0
    damage_taken_penalty: float = 0.55
    bubble_touch_penalty: float = 0.35
    bomb_wasted_penalty: float = 0.25
    sword_whiff_penalty: float = 0.025
    step_penalty: float = 0.002
    clear_bonus: float = 4.0
    clear_hp_bonus: float = 2.0
    hitless_bonus: float = 0.0
    exited_room_penalty: float = 6.5
    death_penalty: float = 4.5
    timeout_penalty: float = 5.5
    no_damage_penalty: float = 5.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_reward_config(preset: str = "v2", *, gamma: float = 0.996, **overrides: Any) -> RewardConfig:
    """Build a named RewardConfig preset with optional field overrides."""
    key = preset.strip().lower()
    if key == "v2":
        base: dict[str, Any] = {"gamma": float(gamma)}
    elif key == "v3":
        # Damage-disciplined reward preset preserving M30 failure-cost symmetry
        base = {
            "gamma": float(gamma),
            "damage_taken_penalty": 0.85,
            "clear_hp_bonus": 3.5,
            "hitless_bonus": 1.0,
            "exited_room_penalty": 8.0,
            "death_penalty": 4.5,
            "timeout_penalty": 7.5,
            "no_damage_penalty": 7.5,
        }
    else:
        raise ValueError(f"Unknown reward preset {preset!r}; expected 'v2' or 'v3'")
    for k, v in overrides.items():
        if v is not None:
            base[k] = float(v)
    return RewardConfig(**base)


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
        self._ep_damage_taken: np.ndarray | None = None

    def reward(self, step: StepData) -> np.ndarray:
        rc = self.reward_cfg
        n = len(step.terminated)
        if self._prev_phi is None or len(self._prev_phi) != n:
            self._prev_phi = np.zeros(n, dtype=np.float32)
        if self._ep_damage_taken is None or len(self._ep_damage_taken) != n:
            self._ep_damage_taken = np.zeros(n, dtype=np.float32)

        eff_hp = step.probe.effective_enemy_hp
        init_hp = np.maximum(step.probe.initial_effective_hp, 1.0)
        phi_combat = np.clip(1.0 - eff_hp / init_hp, 0.0, 1.0).astype(np.float32)

        has_nav = "nav_mode" in step.probe and "goal_val" in step.probe
        if has_nav:
            nav_mode = step.probe.nav_mode > 0.5
            phi_nav = np.clip(step.probe.goal_val, 0.0, 1.0).astype(np.float32)
            phi = np.where(nav_mode, phi_nav, phi_combat).astype(np.float32)
            scale = np.where(nav_mode, rc.nav_potential_scale, rc.hp_potential_scale).astype(np.float32)
        else:
            phi = phi_combat
            scale = np.float32(rc.hp_potential_scale)

        # Ng et al. potential shaping: scale * (gamma * phi(s') - phi(s))
        r = (scale * (rc.gamma * phi - self._prev_phi)).astype(np.float32)

        # Zero out potential delta on reset or room exit
        no_shaping = step.reset | (step.events.exited_room > 0.5)
        r = np.where(no_shaping, 0.0, r)

        # Damage, Bubble touch, wasted bomb, sword whiff, time pressure
        ep_dmg = np.where(step.reset, 0.0, self._ep_damage_taken + step.events.damage_taken).astype(np.float32)
        r -= rc.damage_taken_penalty * step.events.damage_taken
        r -= rc.bubble_touch_penalty * step.events.bubble_touched
        r -= rc.bomb_wasted_penalty * step.events.bombs_wasted
        r -= rc.sword_whiff_penalty * step.events.sword_whiffs
        r -= rc.step_penalty

        # Terminal bonuses / penalties
        hp_ratio = step.probe.health_half / np.maximum(step.probe.max_health_half, 1.0)
        cleared = step.ended("room_clear") | step.ended("goal_reached")
        r += np.where(cleared, rc.clear_bonus + rc.clear_hp_bonus * hp_ratio, 0.0)
        if rc.hitless_bonus != 0.0:
            hitless_clear = cleared & (ep_dmg <= 1e-6)
            r += np.where(hitless_clear, rc.hitless_bonus, 0.0)
        r -= np.where(step.ended("exited_room"), rc.exited_room_penalty, 0.0)
        r -= np.where(step.ended("death"), rc.death_penalty, 0.0)
        if rc.timeout_penalty != 0.0:
            r -= np.where(step.ended("time_limit"), rc.timeout_penalty, 0.0)
        if rc.no_damage_penalty != 0.0:
            r -= np.where(step.ended("no_damage"), rc.no_damage_penalty, 0.0)

        r = np.where(step.reset, 0.0, r)
        done = step.terminated | step.truncated
        # Latch initial phi on reset (0.0 in COMBAT, initial goal_val in NAV) so step 1 has zero reset spike
        self._prev_phi = np.where(done, 0.0, phi)
        self._ep_damage_taken = np.where(step.reset | done, 0.0, ep_dmg)
        return r

    def success(self, episode: EpisodeResult) -> bool:
        return episode.reason in ("room_clear", "goal_reached")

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
        hp_half_range: tuple[int, int] | None = None,
        full_hp_prob: float = 0.25,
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
        self.hp_half_range = hp_half_range
        self.full_hp_prob = float(full_hp_prob)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)
        self.ram_overrides = dict(
            ram_overrides
            if ram_overrides is not None
            else {"sword": 1, "bombs": 0, "regular_boomerang": 0, "magic_boomerang": 0}
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        st_name = self.states[int(rng.integers(0, len(self.states)))]
        if self.hp_half_range is not None:
            max_c = self.max_containers
            max_half = 2 * max_c
            if rng.random() < self.full_hp_prob:
                hp_half = max_half
            else:
                lo, hi = self.hp_half_range
                hp_half = int(rng.integers(lo, hi + 1))
            overrides = dict(self.ram_overrides)
            init_intent = Intent.combat(allow_b_item=False, allow_bombs=False)
        elif self.health_half is None:
            hp_half, max_c, overrides, init_intent = sample_goal0_loadout(rng, state_name=st_name)
        else:
            hp_half = int(self.health_half)
            max_c = self.max_containers
            overrides = dict(self.ram_overrides)
            init_intent = Intent.combat(allow_b_item=False, allow_bombs=False)
        if st_name.startswith(("1_53", "1_63", "1_33")):
            primary = "stalfos"
        elif st_name.startswith(("3_5b", "3_5c", "3_59", "3_69")):
            primary = "red_darknut"
        elif st_name.startswith("1_35"):
            primary = "aquamentus"
        else:
            primary = "red_goriya"
        return Scenario(
            name=f"{self.name}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
            archetype="stage0a",
            primary_enemy=primary,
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


class AquamentusMixedTask(CombatTaskBase):
    """Level 1 Boss (`1_35s`) probe supporting Wood Sword melee, Bow+Arrows, and Bombs."""

    name = "stage0a_aquamentus_mixed"
    version = 1

    def __init__(
        self,
        *,
        name: str = "stage0a_aquamentus_mixed",
        states: Sequence[str] | None = None,
        weapon_mode: str = "mixed",
        container_choices: tuple[int, ...] = (3, 3, 3, 4),
        min_hp_half: int = 2,
        full_hp_prob: float = 0.25,
        max_decisions: int = 450,
        no_damage_decisions: int = 240,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.name = str(name)
        discovered = discover_states_for_prefix("1_35")
        self.states = tuple(states) if states is not None else tuple(discovered or ("1_35s_0",))
        mode = weapon_mode.strip().lower()
        if mode not in ("mixed", "melee", "bow", "bomb"):
            raise ValueError(f"Unknown Aquamentus weapon_mode {weapon_mode!r}")
        self.weapon_mode = mode
        self.num_archetypes = 3 if mode == "mixed" else 1
        self.container_choices = tuple(int(c) for c in container_choices)
        self.min_hp_half = int(min_hp_half)
        self.full_hp_prob = float(full_hp_prob)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)

    def _pick_mode(self, rng: np.random.Generator) -> str:
        if self.weapon_mode != "mixed":
            return self.weapon_mode
        u = float(rng.random())
        if u < 0.40:
            return "melee"
        if u < 0.80:
            return "bow"
        return "bomb"

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        st_name = self.states[int(rng.integers(0, len(self.states)))]
        max_c = self.container_choices[int(rng.integers(0, len(self.container_choices)))]
        max_half = 2 * max_c
        if rng.random() < self.full_hp_prob:
            hp_half = max_half
        else:
            lo = min(self.min_hp_half, max_half - 1)
            hp_half = int(rng.integers(lo, max_half))

        mode = self._pick_mode(rng)
        if mode == "bow":
            overrides = {
                "sword": 1,
                "bow": 1,
                "arrows": 1,
                "rupees": 20,
                "bombs": 0,
                "regular_boomerang": 0,
                "magic_boomerang": 0,
            }
            init_intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="bow")
        elif mode == "bomb":
            overrides = {
                "sword": 1,
                "bow": 0,
                "arrows": 0,
                "bombs": 4,
                "bomb_max": 8,
                "regular_boomerang": 0,
                "magic_boomerang": 0,
            }
            init_intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
        else:
            overrides = {
                "sword": 1,
                "bow": 0,
                "arrows": 0,
                "bombs": 0,
                "regular_boomerang": 0,
                "magic_boomerang": 0,
            }
            init_intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)

        return Scenario(
            name=f"{self.name}:{mode}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
            archetype=f"aq_{mode}",
            primary_enemy=f"aquamentus_{mode}",
        )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "states": list(self.states),
            "weapon_mode": self.weapon_mode,
            "container_choices": list(self.container_choices),
            "min_hp_half": self.min_hp_half,
            "full_hp_prob": self.full_hp_prob,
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
        hp_half, max_c, overrides, init_intent = sample_goal0_loadout(rng, state_name=st_name)
        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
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


class L1CombatTask(Goal0CombatTask):
    """Realistic Level 1 + Overworld approach low-HP combat task (11 rooms, Wood Sword + Cortex B-items)."""

    name = "l1_combat"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        max_decisions: int = 600,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
        allow_4_containers: bool = False,
    ) -> None:
        self.allow_4_containers = bool(allow_4_containers)
        super().__init__(
            reward_cfg=reward_cfg,
            gamma=gamma,
            states_dir=states_dir,
            buckets=L1_COMBAT_BUCKETS,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            rkey = self.selector.next(rng)
            bname, enemy_label, discovered = self._rooms[rkey]
            st_name = discovered[int(rng.integers(0, len(discovered)))]
        else:
            b_idx = int(rng.choice(len(self._resolved), p=self._probs))
            bname, _, states = self._resolved[b_idx]
            st_name, enemy_label = states[int(rng.integers(0, len(states)))]
        hp_half, max_c, overrides, init_intent = sample_l1_combat_loadout(
            rng,
            archetype=bname,
            state_name=st_name,
            allow_4_containers=self.allow_4_containers,
        )
        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
            archetype=bname,
            primary_enemy=enemy_label,
        )



def _build_goal0_l1_focus_buckets(l1_weight: float = 0.65) -> dict[str, tuple[float, tuple[tuple[str, str], ...]]]:
    """Combine L1_COMBAT_BUCKETS (65%) with broader GOAL0_BUCKETS (35%) for generalist retention."""
    out: dict[str, tuple[float, tuple[tuple[str, str], ...]]] = {}
    l1_total = sum(w for w, _ in L1_COMBAT_BUCKETS.values())
    for k, (w, entries) in L1_COMBAT_BUCKETS.items():
        out[k] = (l1_weight * (w / l1_total), entries)
    g0_weight = 1.0 - l1_weight
    g0_total = sum(w for w, _ in GOAL0_BUCKETS.values())
    for k, (w, entries) in GOAL0_BUCKETS.items():
        out[k] = (g0_weight * (w / g0_total), entries)
    return out


class Goal0L1FocusTask(Goal0CombatTask):
    """65% Level 1 low-HP mastery + 35% broader Goal 0 Overworld/L1-L3 generalist retention."""

    name = "goal0_l1_focus"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        l1_weight: float = 0.65,
        max_decisions: int = 600,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
    ) -> None:
        self.l1_weight = float(l1_weight)
        super().__init__(
            reward_cfg=reward_cfg,
            gamma=gamma,
            states_dir=states_dir,
            buckets=_build_goal0_l1_focus_buckets(self.l1_weight),
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            rkey = self.selector.next(rng)
            bname, enemy_label, discovered = self._rooms[rkey]
            st_name = discovered[int(rng.integers(0, len(discovered)))]
        else:
            b_idx = int(rng.choice(len(self._resolved), p=self._probs))
            bname, _, states = self._resolved[b_idx]
            st_name, enemy_label = states[int(rng.integers(0, len(states)))]

        if bname.startswith("L1_"):
            hp_half, max_c, overrides, init_intent = sample_l1_combat_loadout(
                rng,
                archetype=bname,
                state_name=st_name,
                allow_4_containers=True,
            )
        else:
            hp_half, max_c, overrides, init_intent = sample_goal0_loadout(rng, state_name=st_name)

        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
            archetype=bname,
            primary_enemy=enemy_label,
        )


# ---------------------------------------------------------------------------
# Stage 1a: Multi-Intent Navigation (`GOTO_POINT` + `EXIT_EDGE` + Caves)
# ---------------------------------------------------------------------------
_NAV_META_CACHE: dict[tuple[str | None, str], dict[str, Any]] = {}

NAV_L1_EMPTY_PREFIXES: tuple[str, ...] = (
    "0_77",
    "0_77cave",
    "0_47",
    "0_48",
    "1_73",
    "1_22",
    "1_36",
)
NAV_L1_CONTESTED_PREFIXES: tuple[str, ...] = (
    "0_67",
    "0_57",
    "0_37",
    "0_78",
    "0_68",
    "0_58",
    "0_38",
    "0_76",
    "0_66",
    "0_56",
    "1_63",
    "1_53",
    "1_43",
    "1_44",
    "1_45",
    "1_33",
    "1_23",
    "1_7fcave",
)
NAV_L1_CAVE_PREFIXES: tuple[str, ...] = (
    "0_77",
    "0_37",
    "0_66",
    "0_74",
    "0_44",
    "0_45",
    "0_34",
    "0_2c",
    "0_2d",
    "0_2f",
    "0_21",
    "0_22",
)


def _scan_nav_room_meta(state_name: str, states_dir: Path | None = None) -> dict[str, Any]:
    """Scan and cache reachable waypoints, pickups, cave entrances, and exits for one state."""
    key = (str(states_dir) if states_dir is not None else None, state_name)
    cached = _NAV_META_CACHE.get(key)
    if cached is not None:
        return cached

    from .stepper import ZeldaSession

    sess = ZeldaSession(seed=0, states_dir=str(states_dir) if states_dir is not None else None)
    out = sess.reset(state=state_name, ram_overrides={"keys": 2, "sword": 1}, seed=0)
    g = out.obs["grid"]
    ex = out.obs["exits"]
    lx, ly = float(out.privileged.probe[14]), float(out.privileged.probe[15])
    r0 = max(0, min(GRID_ROWS - 1, (int(ly) - GAMEPLAY_START_Y) // 8))
    c0 = max(0, min(GRID_COLS - 1, int(lx) // 8))
    r1, c1 = min(GRID_ROWS, r0 + 2), min(GRID_COLS, c0 + 2)

    # 1. Reachable non-spawn N/S/W/E exits (open or key-locked)
    valid_exits: list[str] = []
    for di, d in enumerate(("N", "S", "W", "E")):
        if ex[di, 0] > 0.5 and (ex[di, 1] > 0.5 or ex[di, 2] > 0.5):
            gg = compute_goal_grid(g, Intent.exit_edge(d), has_key=True)
            gv = float(gg[r0:r1, c0:c1].max())
            if 0.01 < gv < 0.72:
                valid_exits.append(d)

    # 2. Reachable cave / dungeon entrance target (TILE_STAIRS_CAVE)
    cave_target: tuple[float, float] | None = None
    stairs = np.argwhere(g == TILE_STAIRS_CAVE)
    if len(stairs) > 0:
        sr, sc_ = float(stairs[:, 0].mean()), float(stairs[:, 1].mean())
        tx, ty = sc_ * 8.0 + 4.0, float(GAMEPLAY_START_Y) + sr * 8.0 + 4.0
        gg = compute_goal_grid(g, Intent.goto_point(tx, ty), has_key=True)
        gv = float(gg[r0:r1, c0:c1].max())
        if gv > 0.01 and ((lx - tx) ** 2 + (ly - ty) ** 2) >= 28.0 ** 2:
            cave_target = (tx, ty)

    # 3. Reachable interior walkable waypoints via BFS from Link's spawn cell
    # Reuse compute_goal_grid seeded at Link's position to find all connected walkable tiles!
    reach_from_link = compute_goal_grid(g, Intent.goto_point(lx, ly), has_key=False)
    waypoints: list[tuple[float, float]] = []
    for r in range(2, GRID_ROWS - 2):
        for c in range(2, GRID_COLS - 2):
            if g[r, c] == TILE_WALKABLE and reach_from_link[r, c] > 0.005:
                wx = float(c * 8 + 4)
                wy = float(GAMEPLAY_START_Y + r * 8 + 4)
                if ((lx - wx) ** 2 + (ly - wy) ** 2) >= 48.0 ** 2:
                    waypoints.append((wx, wy))

    # 4. Visible pickup targets (e.g., Wood Sword in 0_77cave, Triforce in 1_36w, Bow in 1_7fcave)
    pickups: list[tuple[float, float]] = []
    pmask = out.obs["pickup_mask"]
    pfeats = out.obs["pickups"]
    for i in range(len(pmask)):
        if bool(pmask[i]):
            px = float(pfeats[i, 10]) * 256.0
            py = float(pfeats[i, 11]) * 176.0 + 64.0
            if ((lx - px) ** 2 + (ly - py) ** 2) >= 24.0 ** 2:
                gg = compute_goal_grid(g, Intent.goto_point(px, py), has_key=True)
                if float(gg[r0:r1, c0:c1].max()) > 0.01:
                    pickups.append((px, py))

    meta = {
        "valid_exits": tuple(valid_exits),
        "cave_target": cave_target,
        "waypoints": tuple(waypoints),
        "pickups": tuple(pickups),
    }
    _NAV_META_CACHE[key] = meta
    return meta


class NavL1Task(CombatTaskBase):
    """BotA-style multi-intent navigation benchmark & training suite over Overworld + Level 1.

    Covers 5 archetypes (strictly fair `intent_vec` + Dijkstra `goal_grid`):
      - `nav_goto_empty` (20%): interior waypoints & pickups in empty/cave/L1 rooms
      - `nav_goto_contested` (25%): interior waypoints & pickups in enemy-occupied rooms
      - `nav_goto_cave` (15%): entering caves & Level 1 dungeon entrance (`0_77`, `0_37`, etc.)
      - `nav_exit_empty` (15%): commanded N/S/W/E exit (open & key-locked) in safe rooms
      - `nav_exit_contested` (25%): commanded N/S/W/E exit through enemy-occupied rooms
    """

    name = "nav_l1"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        max_decisions: int = 240,
        no_damage_decisions: int = 0,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.states_dir = states_dir
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)
        self.adaptive = bool(adaptive)

        def _collect(prefixes: Sequence[str], predicate: Any) -> list[tuple[str, str]]:
            items: list[tuple[str, str]] = []
            for pfx in prefixes:
                sts = discover_states_for_prefix(pfx, states_dir=states_dir)
                # Use one canonical variant per doorway suffix (`_0`) for fast scanning,
                # then keep all `_0/_1/_2` seeds whose `_0` satisfies predicate.
                groups: dict[str, list[str]] = {}
                for st in sts:
                    base = st.rsplit("_", 1)[0] if st[-1].isdigit() and "_" in st else st
                    groups.setdefault(base, []).append(st)
                for base, group_sts in groups.items():
                    meta = _scan_nav_room_meta(group_sts[0], states_dir=states_dir)
                    if predicate(meta):
                        for st in group_sts:
                            _NAV_META_CACHE[(str(states_dir) if states_dir is not None else None, st)] = meta
                            items.append((base, st))
            return items

        goto_empty = _collect(NAV_L1_EMPTY_PREFIXES, lambda m: bool(m["waypoints"] or m["pickups"]))
        goto_contested = _collect(NAV_L1_CONTESTED_PREFIXES, lambda m: bool(m["waypoints"] or m["pickups"]))
        goto_cave = _collect(NAV_L1_CAVE_PREFIXES, lambda m: m["cave_target"] is not None)
        exit_empty = _collect(NAV_L1_EMPTY_PREFIXES, lambda m: bool(m["valid_exits"]))
        exit_contested = _collect(NAV_L1_CONTESTED_PREFIXES, lambda m: bool(m["valid_exits"]))

        raw_buckets = [
            ("nav_goto_empty", 0.20, goto_empty),
            ("nav_goto_contested", 0.25, goto_contested),
            ("nav_goto_cave", 0.15, goto_cave),
            ("nav_exit_empty", 0.15, exit_empty),
            ("nav_exit_contested", 0.25, exit_contested),
        ]
        self._resolved: list[tuple[str, float, list[tuple[str, str]]]] = []
        self._rooms: dict[str, tuple[str, str, list[str]]] = {}
        room_keys: list[str] = []
        room_priors: list[float] = []

        for bname, weight, entries in raw_buckets:
            if not entries:
                continue
            by_base: dict[str, list[str]] = {}
            for base, st in entries:
                by_base.setdefault(base, []).append(st)
            self._resolved.append((bname, float(weight), entries))
            per_w = float(weight) / len(by_base)
            for base, sts in by_base.items():
                rkey = f"{bname}:{base}"
                self._rooms[rkey] = (bname, base, sts)
                room_keys.append(rkey)
                room_priors.append(per_w)

        total_w = sum(w for _, w, _ in self._resolved)
        self._probs = np.array([w / total_w for _, w, _ in self._resolved], dtype=np.float64)
        self.selector: ProbabilisticSelector | None = (
            ProbabilisticSelector(room_keys, base_priors=room_priors) if self.adaptive and room_keys else None
        )
        self._state_to_room_key: dict[str, str] = {}
        for rkey, (bname, _, sts) in self._rooms.items():
            for st in sts:
                self._state_to_room_key[f"{bname}:{st}"] = rkey

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            rkey = self.selector.next(rng)
            bname, base, sts = self._rooms[rkey]
            st_name = sts[int(rng.integers(0, len(sts)))]
        else:
            b_idx = int(rng.choice(len(self._resolved), p=self._probs))
            bname, _, entries = self._resolved[b_idx]
            base, st_name = entries[int(rng.integers(0, len(entries)))]

        meta = _scan_nav_room_meta(st_name, states_dir=self.states_dir)
        max_c = 3
        hp_half = 6 if rng.random() < 0.20 else int(rng.integers(2, 6))
        overrides: dict[str, int] = {
            "sword": 1,
            "keys": 2,
            "bombs": 0,
            "regular_boomerang": 0,
            "magic_boomerang": 0,
        }

        if bname in ("nav_exit_empty", "nav_exit_contested"):
            exits = meta["valid_exits"]
            direction = exits[int(rng.integers(0, len(exits)))]
            intent = Intent.exit_edge(direction, allow_b_item=False, allow_bombs=False)
            primary = f"{bname}_{direction}"
        elif bname == "nav_goto_cave":
            tx, ty = meta["cave_target"]
            intent = Intent.goto_point(tx, ty, allow_b_item=False, allow_bombs=False)
            primary = f"cave_{base}"
        else:
            pickups = meta["pickups"]
            waypoints = meta["waypoints"]
            if pickups and (not waypoints or rng.random() < 0.60):
                tx, ty = pickups[int(rng.integers(0, len(pickups)))]
                primary = f"pickup_{base}"
            else:
                tx, ty = waypoints[int(rng.integers(0, len(waypoints)))]
                primary = f"point_{base}"
            intent = Intent.goto_point(tx, ty, allow_b_item=False, allow_bombs=False)

        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "goal_reached", "exited_room"),
            initial_intent=intent,
            archetype=bname,
            primary_enemy=primary,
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
        })
        return base


class MultiIntentL1Task(CombatTaskBase):
    """Unified Stage 1a training task: 45% Navigation (`nav_l1`) + 35% L1 Combat + 20% Goal 0 Combat."""

    name = "multi_intent_l1"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        nav_weight: float = 0.45,
        l1_weight: float = 0.35,
        goal0_weight: float = 0.20,
        max_decisions: int = 600,
        nav_max_decisions: int = 240,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.adaptive = bool(adaptive)
        self.nav_task = NavL1Task(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=nav_max_decisions,
            no_damage_decisions=0,
            adaptive=adaptive,
        )
        self.l1_task = L1CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
            allow_4_containers=True,
        )
        self.goal0_task = Goal0CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )
        w = np.array([float(nav_weight), float(l1_weight), float(goal0_weight)], dtype=np.float64)
        self._mix_probs = w / w.sum()
        self._subtasks = (self.nav_task, self.l1_task, self.goal0_task)
        self.num_archetypes = (
            len(self.nav_task._resolved) + len(self.l1_task._resolved) + len(self.goal0_task._resolved)
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        idx = int(rng.choice(3, p=self._mix_probs))
        return self._subtasks[idx].scenario(rng, env_index, episode_index)

    def on_episode_end(self, episode: EpisodeResult) -> None:
        arch = str(episode.scenario.get("archetype", ""))
        if arch.startswith("nav_"):
            self.nav_task.on_episode_end(episode)
        elif arch.startswith("L1_"):
            self.l1_task.on_episode_end(episode)
        else:
            self.goal0_task.on_episode_end(episode)

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "adaptive": self.adaptive,
            "mix_probs": [round(float(x), 3) for x in self._mix_probs],
            "nav_rooms": len(self.nav_task._rooms),
            "l1_rooms": len(self.l1_task._rooms),
            "goal0_rooms": len(self.goal0_task._rooms),
        })
        return base


class DodongoTask(CombatTaskBase):
    """Isolated Level 2 Boss (`2_0es`) Dodongo bomb-feeding / smoke-stun probe."""

    name = "stage0a_dodongo"
    version = 1

    def __init__(
        self,
        *,
        name: str = "stage0a_dodongo",
        container_choices: tuple[int, ...] = (4, 5),
        min_hp_half: int = 4,
        full_hp_prob: float = 0.25,
        max_decisions: int = 450,
        no_damage_decisions: int = 240,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.name = str(name)
        self.states = tuple(discover_states_for_prefix("2_0e") or ("2_0es_0",))
        self.container_choices = tuple(int(c) for c in container_choices)
        self.min_hp_half = int(min_hp_half)
        self.full_hp_prob = float(full_hp_prob)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        st_name = self.states[int(rng.integers(0, len(self.states)))]
        max_c = self.container_choices[int(rng.integers(0, len(self.container_choices)))]
        max_half = 2 * max_c
        hp_half = max_half if rng.random() < self.full_hp_prob else int(rng.integers(min(self.min_hp_half, max_half - 1), max_half))
        sword_tier = 1 if rng.random() < 0.60 else 2
        return Scenario(
            name=f"{self.name}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides={"sword": sword_tier, "bombs": 8, "bomb_max": 8, "regular_boomerang": 0, "magic_boomerang": 0},
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb"),
            archetype="dodongo_bomb",
            primary_enemy="dodongo",
        )


class ManhandlaTask(CombatTaskBase):
    """Isolated Level 3 Boss (`3_4dw`) Manhandla probe (50% Combat Bombs / 50% White Sword melee)."""

    name = "stage0a_manhandla"
    version = 1

    def __init__(
        self,
        *,
        name: str = "stage0a_manhandla",
        weapon_mode: str = "mixed",
        container_choices: tuple[int, ...] = (5, 6),
        min_hp_half: int = 5,
        full_hp_prob: float = 0.25,
        max_decisions: int = 450,
        no_damage_decisions: int = 240,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.name = str(name)
        self.states = tuple(discover_states_for_prefix("3_4d") or ("3_4dw_0",))
        self.weapon_mode = weapon_mode.strip().lower()
        self.num_archetypes = 2 if self.weapon_mode == "mixed" else 1
        self.container_choices = tuple(int(c) for c in container_choices)
        self.min_hp_half = int(min_hp_half)
        self.full_hp_prob = float(full_hp_prob)
        self.max_decisions = int(max_decisions)
        self.no_damage_decisions = int(no_damage_decisions)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        st_name = self.states[int(rng.integers(0, len(self.states)))]
        max_c = self.container_choices[int(rng.integers(0, len(self.container_choices)))]
        max_half = 2 * max_c
        hp_half = max_half if rng.random() < self.full_hp_prob else int(rng.integers(min(self.min_hp_half, max_half - 1), max_half))
        mode = self.weapon_mode if self.weapon_mode != "mixed" else ("bomb" if rng.random() < 0.50 else "sword")
        if mode == "bomb":
            overrides = {"sword": 2, "bombs": 8, "bomb_max": 8, "regular_boomerang": 0, "magic_boomerang": 0}
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
        else:
            overrides = {"sword": 2, "bombs": 0, "bomb_max": 8, "regular_boomerang": 0, "magic_boomerang": 0}
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
        return Scenario(
            name=f"{self.name}:{mode}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=intent,
            archetype=f"manhandla_{mode}",
            primary_enemy=f"manhandla_{mode}",
        )


class L2L3CombatTask(Goal0CombatTask):
    """Complete Level 2 & Level 3 combat suite (18 rooms across 7 archetypes) with partial L3 gear upgrades."""

    name = "l2_l3_combat"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        max_decisions: int = 600,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
    ) -> None:
        super().__init__(
            reward_cfg=reward_cfg,
            gamma=gamma,
            states_dir=states_dir,
            buckets=L2_L3_COMBAT_BUCKETS,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            rkey = self.selector.next(rng)
            bname, enemy_label, discovered = self._rooms[rkey]
            st_name = discovered[int(rng.integers(0, len(discovered)))]
        else:
            b_idx = int(rng.choice(len(self._resolved), p=self._probs))
            bname, _, states = self._resolved[b_idx]
            st_name, enemy_label = states[int(rng.integers(0, len(states)))]
        hp_half, max_c, overrides, init_intent = sample_l2_l3_combat_loadout(
            rng,
            archetype=bname,
            state_name=st_name,
        )
        return Scenario(
            name=f"{bname}:{st_name}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=self.no_damage_decisions,
            end_on=("death", "room_clear", "exited_room"),
            initial_intent=init_intent,
            archetype=bname,
            primary_enemy=enemy_label,
        )


class L2L3FocusTask(CombatTaskBase):
    """Joint L2/L3 mastery + L1 & navigation retention: 65% l2_l3_combat + 20% l1_combat + 15% nav_l1."""

    name = "l2_l3_focus"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        l23_weight: float = 0.65,
        l1_weight: float = 0.20,
        nav_weight: float = 0.15,
        max_decisions: int = 600,
        nav_max_decisions: int = 240,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.adaptive = bool(adaptive)
        self.l23_task = L2L3CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )
        self.l1_task = L1CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
            allow_4_containers=True,
        )
        self.nav_task = NavL1Task(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=nav_max_decisions,
            no_damage_decisions=0,
            adaptive=adaptive,
        )
        w = np.array([float(l23_weight), float(l1_weight), float(nav_weight)], dtype=np.float64)
        self._mix_probs = w / w.sum()
        self._subtasks = (self.l23_task, self.l1_task, self.nav_task)
        self.num_archetypes = (
            len(self.l23_task._resolved) + len(self.l1_task._resolved) + len(self.nav_task._resolved)
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        idx = int(rng.choice(3, p=self._mix_probs))
        return self._subtasks[idx].scenario(rng, env_index, episode_index)

    def on_episode_end(self, episode: EpisodeResult) -> None:
        arch = str(episode.scenario.get("archetype", ""))
        if arch.startswith(("L2_", "L3_")):
            self.l23_task.on_episode_end(episode)
        elif arch.startswith("L1_"):
            self.l1_task.on_episode_end(episode)
        elif arch.startswith("nav_"):
            self.nav_task.on_episode_end(episode)

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "adaptive": self.adaptive,
            "mix_probs": [round(float(x), 3) for x in self._mix_probs],
            "l23_rooms": len(self.l23_task._rooms),
            "l1_rooms": len(self.l1_task._rooms),
            "nav_rooms": len(self.nav_task._rooms),
        })
        return base


class PushBombTask(CombatTaskBase):
    """Directional ``PUSH_BLOCK`` (N/S/W/E) & ``BOMB_POINT`` (intact walls + interior) training/eval task.

    - ``push_block_N/S/W/E`` (60%): balanced across all 4 cardinal directions on ``1_22c``, ``1_22e``,
      ``5_06c``, ``5_06w`` (N/S/E) and ``states/1_42_cleared.state`` (N/S/W/E, weighted so W is equally
      represented). Succeeds ONLY when the target 2x2 block lands in the exact commanded direction;
      pushing in any wrong direction terminates immediately as failure.
    - ``bomb_point_wall`` / ``bomb_point_interior`` (40%): intact bombable dungeon walls (``1_53s`` N,
      ``1_44w`` S, ``2_1es`` E, ``3_5bs`` E, ``3_4cs`` E) plus interior/wall bomb targets in calm rooms
      (``1_73s``, ``1_36w``, ``1_22c``, ``1_42_cleared``) covering all 4 cardinal walls.
    """

    name = "push_bomb"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        max_decisions: int = 240,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.states_dir = states_dir
        self.max_decisions = int(max_decisions)
        self.adaptive = bool(adaptive)

        states_root = Path(__file__).resolve().parents[2] / "states"
        local_1_42_all = [
            str(p)
            for p in (
                states_root / "1_42_cleared.state",
                states_root / "1_42_cleared_nw.state",
                states_root / "1_42_cleared_ne.state",
                states_root / "1_42_cleared_se.state",
            )
            if p.exists()
        ]
        self._local_1_42: str | None = local_1_42_all[0] if local_1_42_all else None

        # Push specs: (archetype, state_list, tx, ty, direction)
        push_entries: dict[str, list[tuple[list[str], float, float, str]]] = {
            "push_N": [],
            "push_S": [],
            "push_W": [],
            "push_E": [],
        }
        for pfx in ("1_22c", "1_22e", "5_06c", "5_06w"):
            sts = discover_states_for_prefix(pfx, states_dir=states_dir)
            if sts:
                for d in ("N", "S", "E"):
                    push_entries[f"push_{d}"].append((sts, 96.0, 136.0, d))
        if local_1_42_all:
            # Add all 4 spawn quadrants (SW, NW, NE, SE) across all 4 push directions (N, S, W, E)
            # weighted 2x so approaching from the opposite side of a block is thoroughly practiced!
            for d in ("N", "S", "W", "E"):
                push_entries[f"push_{d}"].append((local_1_42_all, 112.0, 136.0, d))
                push_entries[f"push_{d}"].append((local_1_42_all, 112.0, 136.0, d))

        # Intact bombable dungeon walls: (state_list, tx, ty, wall_dir)
        bomb_wall_entries: list[tuple[list[str], float, float, str]] = []
        for pfx, tx, ty, bdir in (
            ("1_53s", 120.0, 88.0, "N"),
            ("1_44w", 120.0, 196.0, "S"),
            ("2_1es", 216.0, 141.0, "E"),
            ("3_5bs", 216.0, 141.0, "E"),
            ("3_4cs", 216.0, 141.0, "E"),
        ):
            sts = discover_states_for_prefix(pfx, states_dir=states_dir)
            if sts:
                bomb_wall_entries.append((sts, tx, ty, bdir))

        # General interior & 4-wall bomb points in calm rooms
        bomb_open_entries: list[tuple[list[str], float, float, str | None]] = []
        calm_specs: list[tuple[str, list[tuple[float, float]]]] = [
            ("1_73s", [(120.0, 141.0), (64.0, 141.0), (184.0, 141.0), (120.0, 100.0)]),
            ("1_36w", [(48.0, 93.0), (48.0, 189.0), (192.0, 189.0)]),
            ("1_22c", [(48.0, 141.0), (192.0, 141.0), (120.0, 88.0), (120.0, 196.0)]),
        ]
        for pfx, pts in calm_specs:
            sts = discover_states_for_prefix(pfx, states_dir=states_dir)
            if sts:
                for tx, ty in pts:
                    bomb_open_entries.append((sts, tx, ty, None))
        if self._local_1_42 is not None:
            for tx, ty in ((32.0, 141.0), (216.0, 141.0), (120.0, 88.0), (120.0, 196.0)):
                bomb_open_entries.append(([self._local_1_42], tx, ty, None))

        raw_buckets: list[tuple[str, float, list[tuple[str, list[str], float, float, str | None]]]] = []
        for d in ("N", "S", "W", "E"):
            ent = push_entries[f"push_{d}"]
            if ent:
                raw_buckets.append(
                    (f"push_{d}", 0.15, [("push", sts, tx, ty, bdir) for sts, tx, ty, bdir in ent])
                )
        if bomb_wall_entries:
            raw_buckets.append(
                ("bomb_wall", 0.22, [("bomb", sts, tx, ty, bdir) for sts, tx, ty, bdir in bomb_wall_entries])
            )
        if bomb_open_entries:
            raw_buckets.append(
                ("bomb_point", 0.18, [("bomb", sts, tx, ty, bdir) for sts, tx, ty, bdir in bomb_open_entries])
            )

        self._resolved = raw_buckets
        total_w = sum(w for _, w, _ in raw_buckets)
        self._probs = np.array([w / total_w for _, w, _ in raw_buckets], dtype=np.float64)
        self._bucket_map = {bname: entries for bname, _, entries in raw_buckets}
        self.selector: ProbabilisticSelector | None = (
            ProbabilisticSelector(
                [b for b, _, _ in raw_buckets],
                base_priors=[w / total_w for _, w, _ in raw_buckets],
            )
            if self.adaptive and raw_buckets
            else None
        )
        self.num_archetypes = len(raw_buckets)

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        if self.selector is not None:
            bname = self.selector.next(rng)
            entries = self._bucket_map[bname]
        else:
            idx = int(rng.choice(len(self._resolved), p=self._probs))
            bname, _, entries = self._resolved[idx]

        kind, sts, tx, ty, bdir = entries[int(rng.integers(0, len(entries)))]
        st_name = sts[int(rng.integers(0, len(sts)))]
        st_label = Path(st_name).stem

        if kind == "push":
            assert bdir is not None
            max_c = 4
            hp_half = int(rng.integers(4, 9))
            overrides = {
                "sword": 1,
                "bombs": 0,
                "regular_boomerang": 0,
                "magic_boomerang": 0,
            }
            intent = Intent.push_block(tx, ty, bdir, allow_b_item=False, allow_bombs=False)
            primary = f"push_{bdir}_{st_label}"
        else:
            max_c = 5
            hp_half = int(rng.integers(5, 11))
            overrides = {
                "sword": 2,
                "bombs": 8,
                "bomb_max": 8,
                "regular_boomerang": 0,
                "magic_boomerang": 0,
            }
            intent = Intent.bomb_point(tx, ty, direction=bdir, allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
            primary = f"bomb_{bdir or 'pt'}_{st_label}"

        return Scenario(
            name=f"{bname}:{st_label}",
            state=st_name,
            health_half=hp_half,
            max_containers=max_c,
            ram_overrides=overrides,
            max_decisions=self.max_decisions,
            no_damage_decisions=0,
            end_on=("death", "goal_reached", "exited_room"),
            initial_intent=intent,
            archetype=bname,
            primary_enemy=primary,
        )

    def on_episode_end(self, episode: EpisodeResult) -> None:
        if self.selector is None:
            return
        bname = str(episode.scenario.get("archetype", ""))
        if bname in self._bucket_map:
            self.selector.record(
                bname,
                success=bool(episode.success),
                health_lost=float(episode.events.get("damage_taken", 0.0)) > 0.0,
            )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "adaptive": self.adaptive,
            "buckets": [b for b, _, _ in self._resolved],
            "max_decisions": self.max_decisions,
        })
        return base


class Stage1bMultiIntentTask(CombatTaskBase):
    """Unified multi-intent mastery: 35% push_bomb + 35% l2_l3_combat + 15% l1_combat + 15% nav_l1."""

    name = "stage1b_multi_intent"
    version = 1

    def __init__(
        self,
        *,
        reward_cfg: RewardConfig | None = None,
        gamma: float | None = None,
        states_dir: Path | None = None,
        pb_weight: float = 0.35,
        l23_weight: float = 0.35,
        l1_weight: float = 0.15,
        nav_weight: float = 0.15,
        max_decisions: int = 600,
        nav_max_decisions: int = 240,
        no_damage_decisions: int = 300,
        adaptive: bool = False,
    ) -> None:
        super().__init__(reward_cfg=reward_cfg, gamma=gamma)
        self.adaptive = bool(adaptive)
        self.pb_task = PushBombTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=nav_max_decisions,
            adaptive=adaptive,
        )
        self.l23_task = L2L3CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
        )
        self.l1_task = L1CombatTask(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=max_decisions,
            no_damage_decisions=no_damage_decisions,
            adaptive=adaptive,
            allow_4_containers=True,
        )
        self.nav_task = NavL1Task(
            reward_cfg=self.reward_cfg,
            states_dir=states_dir,
            max_decisions=nav_max_decisions,
            no_damage_decisions=0,
            adaptive=adaptive,
        )
        w = np.array([float(pb_weight), float(l23_weight), float(l1_weight), float(nav_weight)], dtype=np.float64)
        self._mix_probs = w / w.sum()
        self._subtasks = (self.pb_task, self.l23_task, self.l1_task, self.nav_task)
        self.num_archetypes = (
            self.pb_task.num_archetypes
            + len(self.l23_task._resolved)
            + len(self.l1_task._resolved)
            + len(self.nav_task._resolved)
        )

    def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
        idx = int(rng.choice(4, p=self._mix_probs))
        return self._subtasks[idx].scenario(rng, env_index, episode_index)

    def on_episode_end(self, episode: EpisodeResult) -> None:
        arch = str(episode.scenario.get("archetype", ""))
        if arch.startswith(("push_", "bomb_")):
            self.pb_task.on_episode_end(episode)
        elif arch.startswith(("L2_", "L3_")):
            self.l23_task.on_episode_end(episode)
        elif arch.startswith("L1_"):
            self.l1_task.on_episode_end(episode)
        elif arch.startswith("nav_"):
            self.nav_task.on_episode_end(episode)

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "adaptive": self.adaptive,
            "mix_probs": [round(float(x), 3) for x in self._mix_probs],
            "pb_buckets": self.pb_task.num_archetypes,
            "l23_rooms": len(self.l23_task._rooms),
            "l1_rooms": len(self.l1_task._rooms),
            "nav_rooms": len(self.nav_task._rooms),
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
    if key in ("stage0a_darknut3", "darknut3"):
        # Realistic Dungeon 3 White Sword melee flanking probe (3 Red Darknuts, 0 bombs, 75% sub-full HP)
        defaults: dict[str, Any] = {
            "name": "stage0a_darknut3",
            "states": ("3_5bs_0", "3_5cw_0"),
            "max_containers": 6,
            "hp_half_range": (4, 11),
            "full_hp_prob": 0.25,
            "max_decisions": 450,
            "no_damage_decisions": 240,
            "ram_overrides": {"sword": 2, "bombs": 0, "regular_boomerang": 0, "magic_boomerang": 0},
        }
        defaults.update(kwargs)
        return Stage0aTask(reward_cfg=reward_cfg, **defaults)
    if key in ("stage0a_aquamentus", "aquamentus"):
        defaults = {
            "name": "stage0a_aquamentus",
            "states": ("1_35s_0",),
            "max_containers": 5,
            "hp_half_range": (4, 9),
            "full_hp_prob": 0.25,
            "max_decisions": 450,
            "no_damage_decisions": 240,
            "ram_overrides": {"sword": 1, "bombs": 0, "regular_boomerang": 0, "magic_boomerang": 0},
        }
        defaults.update(kwargs)
        return Stage0aTask(reward_cfg=reward_cfg, **defaults)
    if key in ("stage0a_aquamentus_mixed", "aquamentus_mixed"):
        return AquamentusMixedTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("stage0a_aquamentus_unlock", "aquamentus_unlock"):
        defaults = {
            "name": "stage0a_aquamentus_unlock",
            "weapon_mode": "mixed",
            "container_choices": (6,),
            "min_hp_half": 8,
            "full_hp_prob": 0.20,
            "max_decisions": 450,
            "no_damage_decisions": 240,
        }
        defaults.update(kwargs)
        return AquamentusMixedTask(reward_cfg=reward_cfg, **defaults)
    if key in ("stage0a_aquamentus_melee", "aquamentus_melee"):
        return AquamentusMixedTask(
            name="stage0a_aquamentus_melee",
            weapon_mode="melee",
            reward_cfg=reward_cfg,
            **kwargs,
        )
    if key in ("stage0a_aquamentus_bow", "aquamentus_bow"):
        return AquamentusMixedTask(
            name="stage0a_aquamentus_bow",
            weapon_mode="bow",
            reward_cfg=reward_cfg,
            **kwargs,
        )
    if key in ("stage0a_aquamentus_bomb", "aquamentus_bomb"):
        return AquamentusMixedTask(
            name="stage0a_aquamentus_bomb",
            weapon_mode="bomb",
            reward_cfg=reward_cfg,
            **kwargs,
        )
    if key in ("stage0a_dodongo", "dodongo"):
        return DodongoTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("stage0a_dodongo_unlock", "dodongo_unlock"):
        defaults = {"name": "stage0a_dodongo_unlock", "container_choices": (6,), "min_hp_half": 9, "full_hp_prob": 0.20}
        defaults.update(kwargs)
        return DodongoTask(reward_cfg=reward_cfg, **defaults)
    if key in ("stage0a_manhandla", "manhandla"):
        return ManhandlaTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("l2_l3_combat", "l2_l3"):
        return L2L3CombatTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("l2_l3_focus",):
        return L2L3FocusTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("push_bomb", "stage1b_push_bomb"):
        return PushBombTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("stage1b_multi_intent", "stage1b"):
        return Stage1bMultiIntentTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("l1_combat", "l1"):
        return L1CombatTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("goal0_l1_focus", "l1_focus"):
        return Goal0L1FocusTask(reward_cfg=reward_cfg, **kwargs)
    if key in ("nav_l1", "nav"):
        return NavL1Task(reward_cfg=reward_cfg, **kwargs)
    if key in ("multi_intent_l1", "multi_intent", "stage1a"):
        return MultiIntentL1Task(reward_cfg=reward_cfg, **kwargs)
    if key in ("goal0", "goal0_l1_l3_combat"):
        return Goal0CombatTask(reward_cfg=reward_cfg, **kwargs)
    raise ValueError(
        f"Unknown task {name!r}; expected one of: stage0a_stalfos, stage0a_goriya, "
        "stage0a_stalfos_goriya, stage0a_darknut3, stage0a_aquamentus, "
        "stage0a_aquamentus_mixed, stage0a_aquamentus_unlock, stage0a_aquamentus_melee, "
        "stage0a_aquamentus_bow, stage0a_aquamentus_bomb, l1_combat, goal0_l1_focus, "
        "nav_l1, multi_intent_l1, goal0"
    )
