"""Vision-parity 15 Hz RL harness for The Legend of Zelda (NES)."""
from __future__ import annotations

from .baselines import BaselinePolicy, NullPolicy, StickyRandomPolicy, UniformRandomPolicy, make_baseline
from .constants import ACTION_NVEC, FRAME_SKIP, OBS_VERSION, REASONS
from .env import LozEnv
from .intent import Intent, IntentMode
from .obs import EVENT_NAMES, PROBE_NAMES, DirectEngineExtractor, PrivilegedTracker, zobs_v1_gym_space
from .scenario import (
    GOAL0_BUCKETS,
    Scenario,
    discover_states_for_prefix,
    goal0_sanity_scenario,
    goal1_power_on_scenario,
    sample_goal0_loadout,
)
from .stepper import StepOutcome, ZeldaSession
from .task import Columns, EpisodeResult, Goal0CombatTask, ScenarioTask, StepData, Task
from .vec_env import LozVecEnv

__version__ = "0.1.0"

__all__ = [
    "ACTION_NVEC",
    "BaselinePolicy",
    "Columns",
    "DirectEngineExtractor",
    "EVENT_NAMES",
    "EpisodeResult",
    "FRAME_SKIP",
    "GOAL0_BUCKETS",
    "Goal0CombatTask",
    "Intent",
    "IntentMode",
    "NullPolicy",
    "OBS_VERSION",
    "PROBE_NAMES",
    "PrivilegedTracker",
    "REASONS",
    "Scenario",
    "ScenarioTask",
    "StepData",
    "StepOutcome",
    "StickyRandomPolicy",
    "Task",
    "UniformRandomPolicy",
    "ZeldaSession",
    "LozEnv",
    "LozVecEnv",
    "discover_states_for_prefix",
    "goal0_sanity_scenario",
    "goal1_power_on_scenario",
    "make_baseline",
    "sample_goal0_loadout",
    "zobs_v1_gym_space",
]
