"""Cortex -> Cerebellum Intent contract and encoding (zobs_v1)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any

import numpy as np

from .constants import (
    INTENT_DIM,
    PLAYFIELD_HEIGHT,
    PLAYFIELD_Y_OFFSET,
    FRAME_WIDTH,
)


class IntentMode(IntEnum):
    COMBAT = 0
    GOTO_POINT = 1
    EXIT_EDGE = 2
    BOMB_POINT = 3
    PUSH_BLOCK = 4


NUM_INTENT_MODES = 5
# Push / exit directions: 0=N, 1=S, 2=W, 3=E
DIR_NAMES = ("N", "S", "W", "E")
DIR_NAME_TO_IDX = {"N": 0, "S": 1, "W": 2, "E": 3}


@dataclass(frozen=True)
class Intent:
    """Grounded spatial command from Cortex to Cerebellum.

    - COMBAT: clear enemies in the current room.
    - GOTO_POINT: navigate to pixel target (tx, ty) (pickup, cave mouth, interior waypoint).
    - EXIT_EDGE: leave via edge/door ``direction`` (N/S/W/E) over optional sub-tile ``span`` (lo, hi inclusive).
    - BOMB_POINT: move to (tx, ty), drop bomb, retreat safely.
    - PUSH_BLOCK: push block at (tx, ty) in cardinal ``direction`` (N/S/W/E).
    """

    mode: IntentMode = IntentMode.COMBAT
    tx: float = 128.0
    ty: float = 148.0
    direction: str | None = None          # "N", "S", "W", "E" (for EXIT_EDGE / PUSH_BLOCK)
    span: tuple[int, int] | None = None   # inclusive sub-tile span along border for EXIT_EDGE
    # Cortex-owned inventory & weapon authorization controls (Cerebellum never presses START)
    allow_b_item: bool = True             # authorizes currently equipped non-bomb B-item
    allow_bombs: bool = False             # authorizes combat bomb placement (independent of BOMB_POINT)
    equip_b_item: str | None = None       # optional scripted Cortex inventory swap (e.g. "boomerang", "bomb", "bow")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.name,
            "tx": float(self.tx),
            "ty": float(self.ty),
            "direction": self.direction,
            "span": list(self.span) if self.span is not None else None,
            "allow_b_item": bool(self.allow_b_item),
            "allow_bombs": bool(self.allow_bombs),
            "equip_b_item": self.equip_b_item,
        }

    @classmethod
    def combat(
        cls,
        *,
        allow_b_item: bool = True,
        allow_bombs: bool = False,
        equip_b_item: str | None = None,
    ) -> Intent:
        return cls(
            mode=IntentMode.COMBAT,
            tx=128.0,
            ty=148.0,
            allow_b_item=allow_b_item,
            allow_bombs=allow_bombs,
            equip_b_item=equip_b_item,
        )

    @classmethod
    def goto_point(
        cls,
        tx: float,
        ty: float,
        *,
        allow_b_item: bool = True,
        allow_bombs: bool = False,
        equip_b_item: str | None = None,
    ) -> Intent:
        return cls(
            mode=IntentMode.GOTO_POINT,
            tx=float(tx),
            ty=float(ty),
            allow_b_item=allow_b_item,
            allow_bombs=allow_bombs,
            equip_b_item=equip_b_item,
        )

    @classmethod
    def exit_edge(
        cls,
        direction: str,
        span: tuple[int, int] | None = None,
        tx: float | None = None,
        ty: float | None = None,
        *,
        allow_b_item: bool = True,
        allow_bombs: bool = False,
        equip_b_item: str | None = None,
    ) -> Intent:
        d = direction.upper()
        if d not in DIR_NAME_TO_IDX:
            raise ValueError(f"Unknown exit direction {direction!r}")
        if tx is None or ty is None:
            if d == "N":
                default_tx = (0.5 * (span[0] + span[1]) + 0.5) * 8.0 if span else 128.0
                default_ty = float(PLAYFIELD_Y_OFFSET)
            elif d == "S":
                default_tx = (0.5 * (span[0] + span[1]) + 0.5) * 8.0 if span else 128.0
                default_ty = float(PLAYFIELD_Y_OFFSET + PLAYFIELD_HEIGHT - 8)
            elif d == "W":
                default_tx = 8.0
                default_ty = (
                    PLAYFIELD_Y_OFFSET + (0.5 * (span[0] + span[1]) + 0.5) * 8.0
                    if span
                    else 148.0
                )
            else:
                default_tx = float(FRAME_WIDTH - 8)
                default_ty = (
                    PLAYFIELD_Y_OFFSET + (0.5 * (span[0] + span[1]) + 0.5) * 8.0
                    if span
                    else 148.0
                )
            tx = default_tx if tx is None else tx
            ty = default_ty if ty is None else ty
        return cls(
            mode=IntentMode.EXIT_EDGE,
            tx=float(tx),
            ty=float(ty),
            direction=d,
            span=span,
            allow_b_item=allow_b_item,
            allow_bombs=allow_bombs,
            equip_b_item=equip_b_item,
        )

    @classmethod
    def bomb_point(
        cls,
        tx: float,
        ty: float,
        direction: str | None = None,
        *,
        allow_b_item: bool = False,
        allow_bombs: bool = True,
        equip_b_item: str | None = "bomb",
    ) -> Intent:
        d = direction.upper() if direction is not None else None
        if d is not None and d not in DIR_NAME_TO_IDX:
            raise ValueError(f"Unknown bomb wall direction {direction!r}")
        return cls(
            mode=IntentMode.BOMB_POINT,
            tx=float(tx),
            ty=float(ty),
            direction=d,
            allow_b_item=allow_b_item,
            allow_bombs=allow_bombs,
            equip_b_item=equip_b_item,
        )

    @classmethod
    def push_block(
        cls,
        tx: float,
        ty: float,
        direction: str,
        *,
        allow_b_item: bool = True,
        allow_bombs: bool = False,
        equip_b_item: str | None = None,
    ) -> Intent:
        d = direction.upper()
        if d not in DIR_NAME_TO_IDX:
            raise ValueError(f"Unknown push direction {direction!r}")
        return cls(
            mode=IntentMode.PUSH_BLOCK,
            tx=float(tx),
            ty=float(ty),
            direction=d,
            allow_b_item=allow_b_item,
            allow_bombs=allow_bombs,
            equip_b_item=equip_b_item,
        )


def encode_intent_vec(intent: Intent, link_x: float, link_y: float) -> np.ndarray:
    """Encode ``Intent`` into the 17-d float32 vector specified in zobs_v1.

    Layout:
      [0:5]   mode_oh (COMBAT, GOTO_POINT, EXIT_EDGE, BOMB_POINT, PUSH_BLOCK)
      [5:12]  isotropic [dx/256, dy/256, dist/256, ux, uy, tx/256, (ty-64)/176]
              (zeroed during COMBAT so combat mode has no spurious target pull)
      [12:16] push_dir_oh (N, S, W, E — active only in PUSH_BLOCK)
      [16]    exit_has_span_flag (reserved scalar = 1.0 when EXIT_EDGE has explicit span, else 0.0)
    """
    out = np.zeros(INTENT_DIM, dtype=np.float32)
    out[int(intent.mode)] = 1.0

    if intent.mode != IntentMode.COMBAT:
        dx = float(intent.tx) - float(link_x)
        dy = float(intent.ty) - float(link_y)
        dist = math.hypot(dx, dy)
        ux = dx / dist if dist > 1e-5 else 0.0
        uy = dy / dist if dist > 1e-5 else 0.0
        out[5] = dx / 256.0
        out[6] = dy / 256.0
        out[7] = dist / 256.0
        out[8] = ux
        out[9] = uy
        out[10] = float(intent.tx) / 256.0
        out[11] = (float(intent.ty) - float(PLAYFIELD_Y_OFFSET)) / float(PLAYFIELD_HEIGHT)

    if intent.mode == IntentMode.PUSH_BLOCK and intent.direction in DIR_NAME_TO_IDX:
        out[12 + DIR_NAME_TO_IDX[intent.direction]] = 1.0
    if intent.mode == IntentMode.EXIT_EDGE and intent.span is not None:
        out[16] = 1.0

    return out
