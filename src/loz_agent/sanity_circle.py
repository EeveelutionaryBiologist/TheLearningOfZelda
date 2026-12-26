"""Minimal end-to-end ControlNet IO sanity check: walk in a closed loop on Overworld 0:0x77.

Not a serious RL run — purely verifies the complete end-to-end pipeline:
  NES power-on (0:0x77) -> zobs_v1 (with Intent + geodesic goal_grid) -> obs_to_torch
  -> ControlNet (GRU-256 + Skip) forward + backward (tiny BC fit on 4-waypoint steering)
  -> live deterministic ControlNet inference in LozEnv(record=True) -> TelemetryRecorder
  -> deterministic replay verification & watchable recording for `loz-harness view`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from loz_harness import (
    Intent,
    LozEnv,
    Scenario,
    ScenarioTask,
    TelemetryRecorder,
    verify,
)
from loz_harness.constants import MOVE_E, MOVE_IDLE, MOVE_N, MOVE_S, MOVE_W, WEAPON_NONE

from .model import ControlNet, ModelConfig, configure_device, obs_to_torch

# Clean open-ground clockwise loop in the center of Overworld Start Screen (0:0x77)
CIRCLE_WAYPOINTS: tuple[tuple[float, float, str], ...] = (
    (112.0, 128.0, "NW corner (112, 128)"),
    (152.0, 128.0, "NE corner (152, 128)"),
    (152.0, 168.0, "SE corner (152, 168)"),
    (112.0, 168.0, "SW corner (112, 168)"),
)


def _teacher_move(px: float, py: float, tx: float, ty: float, allow_move: np.ndarray) -> int:
    dx = tx - px
    dy = ty - py
    candidates: list[int] = []
    if abs(dx) >= abs(dy):
        if dx > 2.0:
            candidates.append(MOVE_E)
        elif dx < -2.0:
            candidates.append(MOVE_W)
        if dy > 2.0:
            candidates.append(MOVE_S)
        elif dy < -2.0:
            candidates.append(MOVE_N)
    else:
        if dy > 2.0:
            candidates.append(MOVE_S)
        elif dy < -2.0:
            candidates.append(MOVE_N)
        if dx > 2.0:
            candidates.append(MOVE_E)
        elif dx < -2.0:
            candidates.append(MOVE_W)
    for m in candidates:
        if bool(allow_move[m]):
            return m
    return MOVE_IDLE


def run_start_screen_circle_sanity(
    out_path: str | Path = "recordings/sanity_controlnet_circle_0_77.json",
    *,
    device: str | None = None,
    seed: int = 0,
    train_epochs: int = 60,
    eval_decisions: int = 160,
) -> dict[str, Any]:
    """Fit a tiny BC sanity check on 0:0x77, roll out live ControlNet weights, and save a verified replay."""
    torch.manual_seed(seed)
    dev = configure_device(device)

    sc = Scenario(
        name="start_screen_circle_0_77",
        power_on=True,
        boot_delay=0,
        max_decisions=eval_decisions,
        end_on=("death",),
        initial_intent=Intent.goto_point(CIRCLE_WAYPOINTS[0][0], CIRCLE_WAYPOINTS[0][1]),
        archetype="sanity_io",
        primary_enemy="none",
    )

    # 1. Collect one clean teacher loop on Overworld 0:0x77 (purely for supervised IO fit)
    env = LozEnv(ScenarioTask(sc), record=False)
    demo_obs: list[dict[str, np.ndarray]] = []
    demo_moves: list[int] = []
    wp_idx = 0
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(130):
            px = float(obs["link_hud"][0] * 256.0)
            py = float(obs["link_hud"][1] * 176.0 + 64.0)
            tx, ty, _ = CIRCLE_WAYPOINTS[wp_idx]
            if abs(px - tx) <= 6.0 and abs(py - ty) <= 6.0:
                wp_idx = (wp_idx + 1) % len(CIRCLE_WAYPOINTS)
                tx, ty, _ = CIRCLE_WAYPOINTS[wp_idx]
            intent = Intent.goto_point(tx, ty)
            env.set_intent(intent)
            # Re-extract intent-consistent step by letting the next step consume this intent
            mv = _teacher_move(px, py, tx, ty, obs["allow_move"])
            demo_obs.append({k: v.copy() for k, v in obs.items()})
            demo_moves.append(mv)
            obs, _, term, trunc, _ = env.step([mv, WEAPON_NONE])
            if term or trunc:
                break
    finally:
        env.close()

    # 2. Brief supervised fit of ControlNet (GRU-256 + Skip) over the collected sequence
    net = ControlNet(ModelConfig(core="gru")).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    # Stack T x 1 batch cleanly via obs_to_torch
    stacked_np = {k: np.stack([o[k] for o in demo_obs], axis=0) for k in demo_obs[0]}
    flat_t = obs_to_torch(stacked_np, dev)
    obs_seq = {k: v.unsqueeze(1) for k, v in flat_t.items()}  # (T, 1, ...)
    target_move = torch.tensor(demo_moves, dtype=torch.long, device=dev).unsqueeze(1)  # (T, 1)
    target_weapon = torch.zeros_like(target_move)

    net.train()
    final_loss = 0.0
    for _ in range(train_epochs):
        opt.zero_grad()
        (move_l, wpn_l), _, _ = net.forward_seq(obs_seq)
        loss = F.cross_entropy(move_l.reshape(-1, 5), target_move.reshape(-1)) + F.cross_entropy(
            wpn_l.reshape(-1, 6), target_weapon.reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())

    # 3. Live deterministic ControlNet rollout on a fresh power-on 0:0x77 with TelemetryRecorder
    net.eval()
    roll_env = LozEnv(ScenarioTask(sc), record=True)
    rec = TelemetryRecorder(
        cortex_name="circle-waypoint-cortex (IO sanity)",
        cerebellum_name=f"ControlNet-GRU256 ({net.parameter_breakdown()['total']:,} params)",
    )
    wp_idx = 0
    waypoints_reached = 0
    positions: list[tuple[float, float]] = []
    try:
        obs, _ = roll_env.reset(seed=seed)
        hidden = net.initial_hidden(1, device=dev)
        tx, ty, label = CIRCLE_WAYPOINTS[wp_idx]
        cur_intent = Intent.goto_point(tx, ty)
        roll_env.set_intent(cur_intent)
        rec.record_hippocampus(
            frame=0,
            decision=0,
            op="episode_start",
            level=0,
            room=(7, 7),
            summary="Power-on Start Screen OW 0:0x77 (ControlNet IO sanity check)",
        )
        rec.record_cortex(
            frame=0,
            decision=0,
            trigger="EPISODE_START",
            level=0,
            room=(7, 7),
            intent=cur_intent,
            label=label,
            reason="Begin clockwise circle sanity patrol around 0:0x77",
            thinking="Testing end-to-end zobs_v1 -> ControlNet (GRU-256) -> step_15hz -> Replay Viewer pipeline.",
            notes="Clockwise patrol: NW -> NE -> SE -> SW on Overworld 0:0x77.",
        )

        for dec in range(eval_decisions):
            px = float(obs["link_hud"][0] * 256.0)
            py = float(obs["link_hud"][1] * 176.0 + 64.0)
            positions.append((px, py))

            tx, ty, label = CIRCLE_WAYPOINTS[wp_idx]
            if abs(px - tx) <= 8.0 and abs(py - ty) <= 8.0:
                waypoints_reached += 1
                prev_label = label
                wp_idx = (wp_idx + 1) % len(CIRCLE_WAYPOINTS)
                tx, ty, label = CIRCLE_WAYPOINTS[wp_idx]
                cur_intent = Intent.goto_point(tx, ty)
                roll_env.set_intent(cur_intent)
                rec.record_hippocampus(
                    frame=dec * 4,
                    decision=dec,
                    op="waypoint_reached",
                    level=0,
                    room=(7, 7),
                    summary=f"Reached {prev_label} (total={waypoints_reached})",
                )
                rec.record_cortex(
                    frame=dec * 4,
                    decision=dec,
                    trigger="INTENT_COMPLETED",
                    level=0,
                    room=(7, 7),
                    intent=cur_intent,
                    label=label,
                    reason=f"Advance clockwise to {label}",
                    thinking=f"Link arrived at ({int(px)}, {int(py)}). Issuing next GOTO_POINT so ControlNet steers around the loop.",
                )

            t_obs = obs_to_torch(obs, dev, add_batch_dim=True)
            actions, _, _, _, hidden = net.act_step(t_obs, hidden, deterministic=True)
            act_np = actions[0].cpu().numpy()
            obs, _, term, trunc, _ = roll_env.step(act_np)
            if term or trunc:
                break

        saved = roll_env.save_transcript(
            out_path,
            policy_name="controlnet_gru256_io_sanity",
            telemetry=rec.to_dict(),
        )
    finally:
        roll_env.close()

    verdict = verify(saved)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    return {
        "device": str(dev),
        "params": net.parameter_breakdown()["total"],
        "final_bc_loss": final_loss,
        "waypoints_reached": waypoints_reached,
        "x_span_px": max(xs) - min(xs) if xs else 0.0,
        "y_span_px": max(ys) - min(ys) if ys else 0.0,
        "saved_path": str(saved),
        "replay_ok": bool(verdict["ok"]),
        "signature": verdict["signature"],
    }


if __name__ == "__main__":
    summary = run_start_screen_circle_sanity()
    for k, v in summary.items():
        print(f"{k:20s}: {v}")
