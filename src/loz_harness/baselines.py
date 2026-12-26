"""Fair masked baseline policies (null, uniform, sticky) for loz_harness benchmarking & evals."""
from __future__ import annotations

import numpy as np


class BaselinePolicy:
    """Base interface for vectorized baseline policies over ``zobs_v1``."""

    name: str = "base"

    def reset(self, num_envs: int, seed: int = 0) -> None:
        self._num_envs = int(num_envs)
        self._rng = np.random.default_rng(seed)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError


class NullPolicy(BaselinePolicy):
    """Always outputs (IDLE, NONE)."""

    name = "null"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        n = obs["allow_move"].shape[0]
        return np.zeros((n, 2), dtype=np.int64)


class UniformRandomPolicy(BaselinePolicy):
    """Uniformly samples legal ``(move_face, use_weapon)`` respecting fair ``allow_move`` & ``allow_weapon``."""

    name = "uniform"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        allow_move = obs["allow_move"]
        allow_weapon = obs["allow_weapon"]
        n = allow_move.shape[0]
        actions = np.zeros((n, 2), dtype=np.int64)
        for i in range(n):
            legal_m = np.flatnonzero(allow_move[i])
            legal_w = np.flatnonzero(allow_weapon[i])
            actions[i, 0] = int(legal_m[self._rng.integers(0, len(legal_m))]) if len(legal_m) else 0
            actions[i, 1] = int(legal_w[self._rng.integers(0, len(legal_w))]) if len(legal_w) else 0
        return actions


class StickyRandomPolicy(BaselinePolicy):
    """Holds a legal random action for ``hold`` decisions (re-sampling immediately if masked)."""

    def __init__(self, hold: int = 8) -> None:
        self.hold = max(1, int(hold))
        self.name = f"sticky:{self.hold}"
        self._held: np.ndarray | None = None
        self._rem: np.ndarray | None = None

    def reset(self, num_envs: int, seed: int = 0) -> None:
        super().reset(num_envs, seed)
        self._held = np.zeros((num_envs, 2), dtype=np.int64)
        self._rem = np.zeros(num_envs, dtype=np.int64)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        allow_move = obs["allow_move"]
        allow_weapon = obs["allow_weapon"]
        n = allow_move.shape[0]
        if self._held is None or self._rem is None or len(self._held) != n:
            self.reset(n, seed=0)
        assert self._held is not None and self._rem is not None

        for i in range(n):
            m, w = int(self._held[i, 0]), int(self._held[i, 1])
            still_legal = bool(allow_move[i, m]) and bool(allow_weapon[i, w])
            if self._rem[i] <= 0 or not still_legal:
                legal_m = np.flatnonzero(allow_move[i])
                legal_w = np.flatnonzero(allow_weapon[i])
                self._held[i, 0] = int(legal_m[self._rng.integers(0, len(legal_m))]) if len(legal_m) else 0
                self._held[i, 1] = int(legal_w[self._rng.integers(0, len(legal_w))]) if len(legal_w) else 0
                self._rem[i] = self.hold
            self._rem[i] -= 1
        return self._held.copy()


def make_baseline(spec: str) -> BaselinePolicy:
    s = spec.strip().lower()
    if s == "null":
        return NullPolicy()
    if s == "uniform":
        return UniformRandomPolicy()
    if s.startswith("sticky"):
        parts = s.split(":")
        hold = int(parts[1]) if len(parts) > 1 else 8
        return StickyRandomPolicy(hold=hold)
    raise ValueError(f"Unknown baseline policy spec {spec!r}; expected null, uniform, or sticky:<N>")
