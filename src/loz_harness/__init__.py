"""Vision-parity 15 Hz RL harness for The Legend of Zelda (NES)."""
from __future__ import annotations

from .baselines import BaselinePolicy, NullPolicy, StickyRandomPolicy, UniformRandomPolicy, make_baseline
from .constants import ACTION_NVEC, FRAME_SKIP, OBS_VERSION, REASONS
from .env import LozEnv
from .intent import Intent, IntentMode
from .obs import EVENT_NAMES, PROBE_NAMES, DirectEngineExtractor, PrivilegedTracker, zobs_v1_gym_space
from .replay import (
    TRANSCRIPT_FORMAT,
    TelemetryRecorder,
    build_transcript,
    load_transcript,
    replay_transcript,
    save_transcript,
    synthesize_audio_wav,
    verify,
)
from .scenario import (
    GOAL0_BUCKETS,
    Scenario,
    discover_states_for_prefix,
    goal0_sanity_scenario,
    goal1_power_on_scenario,
    sample_goal0_loadout,
)
from .stepper import StepOutcome, ZeldaSession
from .task import (
    Columns,
    CombatTaskBase,
    EpisodeResult,
    Goal0CombatTask,
    ProbabilisticSelector,
    RewardConfig,
    ScenarioTask,
    Stage0aTask,
    StepData,
    Task,
    make_task,
)
from .vec_env import LozVecEnv
from .viewer import compile_playback, serve_viewer, start_viewer_server

__version__ = "0.1.0"

__all__ = [
    "ACTION_NVEC",
    "BaselinePolicy",
    "Columns",
    "CombatTaskBase",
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
    "ProbabilisticSelector",
    "PrivilegedTracker",
    "REASONS",
    "RewardConfig",
    "Scenario",
    "ScenarioTask",
    "Stage0aTask",
    "StepData",
    "StepOutcome",
    "StickyRandomPolicy",
    "Task",
    "UniformRandomPolicy",
    "ZeldaSession",
    "LozEnv",
    "LozVecEnv",
    "TRANSCRIPT_FORMAT",
    "TelemetryRecorder",
    "build_transcript",
    "compile_playback",
    "discover_states_for_prefix",
    "goal0_sanity_scenario",
    "goal1_power_on_scenario",
    "load_transcript",
    "make_baseline",
    "make_task",
    "replay_transcript",
    "sample_goal0_loadout",
    "save_transcript",
    "serve_viewer",
    "start_viewer_server",
    "synthesize_audio_wav",
    "verify",
    "zobs_v1_gym_space",
]
