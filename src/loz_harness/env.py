"""LozEnv: single-environment Gymnasium wrapper over ``LozVecEnv`` (mirroring ``BotaEnv``)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import gymnasium as gym
from gymnasium.vector import AutoresetMode
import numpy as np

from .intent import Intent
from .task import Task
from .vec_env import LozVecEnv


def _unbatch(info: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in info.items():
        if key.startswith("_"):
            continue
        mask = info.get("_" + key)
        if mask is not None and not mask[0]:
            continue
        out[key] = value[0]
    return out


class LozEnv(gym.Env):
    """Single NES Zelda 1 environment behind the standard Gymnasium API."""

    metadata = {"render_modes": []}

    def __init__(self, task: Task | None = None, **kwargs: Any) -> None:
        for banned in ("num_envs", "workers", "autoreset_mode"):
            if banned in kwargs:
                raise TypeError(f"LozEnv does not take {banned!r}")
        self.vec = LozVecEnv(
            1,
            task,
            workers=1,
            autoreset_mode=AutoresetMode.DISABLED,
            **kwargs,
        )
        self.action_space = self.vec.single_action_space
        self.observation_space = self.vec.single_observation_space

    def set_intent(self, intent: Intent) -> None:
        self.vec.set_intents([intent])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        obs, info = self.vec.reset(seed=seed, options=options)
        return {k: v[0] for k, v in obs.items()}, _unbatch(info)

    def step(
        self,
        action: Any,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.vec.step(np.asarray(action, dtype=np.int64)[None])
        return (
            {k: v[0] for k, v in obs.items()},
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            _unbatch(info),
        )

    def close(self) -> None:
        self.vec.close()

    def transcript(
        self,
        *,
        policy_name: str | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.vec.transcript(0, policy_name=policy_name, telemetry=telemetry)

    def save_transcript(
        self,
        path: str | os.PathLike[str],
        *,
        policy_name: str | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> Path:
        return self.vec.save_transcript(0, path, policy_name=policy_name, telemetry=telemetry)

    def describe(self) -> dict[str, Any]:
        return self.vec.describe()
