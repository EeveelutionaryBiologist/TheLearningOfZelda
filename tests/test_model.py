"""Unit and IO parity tests for ``loz_agent.model.ControlNet`` over ``zobs_v1``."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from loz_agent import ControlNet, ModelConfig, obs_to_torch
from loz_harness.constants import (
    ENEMY_FEATURES,
    EXIT_FEATURES,
    EXIT_SLOTS,
    GRID_COLS,
    GRID_ROWS,
    HOSTILE_FEATURES,
    HUD_MAP_DIM,
    INTENT_DIM,
    LINK_HUD_DIM,
    MAX_ENEMIES,
    MAX_HOSTILE,
    MAX_PICKUPS,
    MAX_WEAPONS,
    PICKUP_FEATURES,
    WEAPON_FEATURES,
)
from loz_harness.env import LozEnv
from loz_harness.scenario import goal0_sanity_scenario
from loz_harness.task import ScenarioTask


def _synthetic_zobs_batch(batch: int = 3, *, empty_entities: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = {
        "link_hud": rng.uniform(0.0, 1.0, size=(batch, LINK_HUD_DIM)).astype(np.float32),
        "exits": rng.uniform(0.0, 1.0, size=(batch, EXIT_SLOTS, EXIT_FEATURES)).astype(np.float32),
        "grid": rng.integers(0, 8, size=(batch, GRID_ROWS, GRID_COLS), dtype=np.uint8),
        "intent_vec": rng.uniform(-1.0, 1.0, size=(batch, INTENT_DIM)).astype(np.float32),
        "goal_grid": rng.uniform(0.0, 1.0, size=(batch, GRID_ROWS, GRID_COLS)).astype(np.float32),
        "enemies": rng.uniform(-1.0, 1.0, size=(batch, MAX_ENEMIES, ENEMY_FEATURES)).astype(np.float32),
        "enemy_mask": np.zeros((batch, MAX_ENEMIES), dtype=np.bool_),
        "hostile": rng.uniform(-1.0, 1.0, size=(batch, MAX_HOSTILE, HOSTILE_FEATURES)).astype(np.float32),
        "hostile_mask": np.zeros((batch, MAX_HOSTILE), dtype=np.bool_),
        "weapons": rng.uniform(-1.0, 1.0, size=(batch, MAX_WEAPONS, WEAPON_FEATURES)).astype(np.float32),
        "weapon_mask": np.zeros((batch, MAX_WEAPONS), dtype=np.bool_),
        "pickups": rng.uniform(-1.0, 1.0, size=(batch, MAX_PICKUPS, PICKUP_FEATURES)).astype(np.float32),
        "pickup_mask": np.zeros((batch, MAX_PICKUPS), dtype=np.bool_),
        "allow_move": np.ones((batch, 5), dtype=np.bool_),
        "allow_weapon": np.ones((batch, 6), dtype=np.bool_),
        "hud_map": rng.integers(0, 16, size=(batch, HUD_MAP_DIM), dtype=np.int16),
    }
    if not empty_entities:
        obs["enemies"][:, :4, 0] = rng.integers(1, 60, size=(batch, 4)).astype(np.float32)
        obs["enemy_mask"][:, :4] = True
        obs["hostile"][:, :3, 0] = rng.integers(83, 93, size=(batch, 3)).astype(np.float32)
        obs["hostile_mask"][:, :3] = True
        obs["weapons"][:, :2, 0] = rng.integers(0x70, 0x76, size=(batch, 2)).astype(np.float32)
        obs["weapon_mask"][:, :2] = True
        obs["pickups"][:, :2, 0] = rng.integers(0x80, 0xA0, size=(batch, 2)).astype(np.float32)
        obs["pickup_mask"][:, :2] = True
    return obs


def test_controlnet_init_params_and_empty_mask_safety() -> None:
    net = ControlNet(ModelConfig(core="gru"))
    bd = net.parameter_breakdown()
    assert bd["total"] > 700_000
    assert bd["core"] > 0

    # Verify GRU update-gate bias b_hz == +1.0 and block-wise orthogonal weight_hh
    h = net.cfg.d_trunk
    assert torch.allclose(net.gru.bias_hh_l0[h : 2 * h], torch.ones(h))
    for k in range(3):
        blk = net.gru.weight_hh_l0[k * h : (k + 1) * h]
        eye = blk @ blk.T
        assert torch.allclose(eye, torch.eye(h), atol=1e-4)

    # Empty entity masks produce finite outputs (no NaN)
    obs = obs_to_torch(_synthetic_zobs_batch(batch=4, empty_entities=True), torch.device("cpu"))
    (ml, wl), v, nh = net.forward_step(obs)
    assert ml.shape == (4, 5)
    assert wl.shape == (4, 6)
    assert v.shape == (4,)
    assert nh is not None and nh.shape == (1, 4, h)
    assert torch.isfinite(ml).all() and torch.isfinite(wl).all() and torch.isfinite(v).all()


def test_controlnet_excludes_hud_map_and_is_entity_permutation_invariant() -> None:
    torch.manual_seed(0)
    net = ControlNet(ModelConfig(core="gru"))
    net.eval()

    raw = _synthetic_zobs_batch(batch=2, empty_entities=False, seed=7)
    raw_hud_changed = {k: v.copy() for k, v in raw.items()}
    raw_hud_changed["hud_map"][:] = 99

    t1 = obs_to_torch(raw, torch.device("cpu"))
    t2 = obs_to_torch(raw_hud_changed, torch.device("cpu"))
    assert "hud_map" not in t1

    with torch.no_grad():
        (m1, w1), v1, _ = net.forward_step(t1)
        (m2, w2), v2, _ = net.forward_step(t2)
    assert torch.equal(m1, m2) and torch.equal(w1, w2) and torch.equal(v1, v2)

    # Permuting active entity slots leaves outputs invariant
    raw_perm = {k: v.copy() for k, v in raw.items()}
    perm = np.array([3, 1, 0, 2])
    raw_perm["enemies"][:, :4] = raw_perm["enemies"][:, perm]
    t3 = obs_to_torch(raw_perm, torch.device("cpu"))
    with torch.no_grad():
        (m3, w3), v3, _ = net.forward_step(t3)
    assert torch.allclose(m1, m3, atol=1e-5)
    assert torch.allclose(w1, w3, atol=1e-5)
    assert torch.allclose(v1, v3, atol=1e-5)


def test_controlnet_action_masks_block_illegal_actions() -> None:
    net = ControlNet(ModelConfig(core="gru"))
    raw = _synthetic_zobs_batch(batch=4, seed=11)
    # Only allow MOVE_IDLE (0) and MOVE_S (2), and WEAPON_NONE (0) and WEAPON_BOOMERANG_B (3)
    raw["allow_move"][:] = False
    raw["allow_move"][:, [0, 2]] = True
    raw["allow_weapon"][:] = False
    raw["allow_weapon"][:, [0, 3]] = True

    t_obs = obs_to_torch(raw, torch.device("cpu"))
    (ml, wl), _, _ = net.forward_step(t_obs)
    assert (ml[:, [1, 3, 4]] <= -1e8).all()
    assert (wl[:, [1, 2, 4, 5]] <= -1e8).all()

    for _ in range(20):
        act, _, _, _, _ = net.act_step(t_obs, deterministic=False)
        assert set(act[:, 0].tolist()).issubset({0, 2})
        assert set(act[:, 1].tolist()).issubset({0, 3})


def test_forward_seq_matches_step_by_step_with_mid_chunk_resets() -> None:
    torch.manual_seed(42)
    net = ControlNet(ModelConfig(core="gru"))
    net.eval()

    T, B = 6, 3
    steps = [obs_to_torch(_synthetic_zobs_batch(batch=B, seed=100 + t), torch.device("cpu")) for t in range(T)]
    obs_seq = {k: torch.stack([s[k] for s in steps], dim=0) for k in steps[0]}
    resets = torch.zeros((T, B), dtype=torch.bool)
    resets[2, 1] = True
    resets[4, 0] = True
    resets[4, 2] = True

    h0 = torch.randn(1, B, net.cfg.d_trunk)
    with torch.no_grad():
        (m_seq, w_seq), v_seq, h_seq = net.forward_seq(obs_seq, hidden0=h0, resets_seq=resets)

        h = h0.clone()
        ms, ws, vs = [], [], []
        for t in range(T):
            keep = (~resets[t]).to(h.dtype).view(1, B, 1)
            h = h * keep
            (mt, wt), vt, h = net.forward_step(steps[t], h)
            ms.append(mt)
            ws.append(wt)
            vs.append(vt)
        assert torch.allclose(m_seq, torch.stack(ms, dim=0), atol=1e-5)
        assert torch.allclose(w_seq, torch.stack(ws, dim=0), atol=1e-5)
        assert torch.allclose(v_seq, torch.stack(vs, dim=0), atol=1e-5)
        assert torch.allclose(h_seq, h, atol=1e-5)


def test_backward_gradient_flows_to_all_encoders_and_mlp_ablation() -> None:
    for core in ("gru", "mlp"):
        net = ControlNet(ModelConfig(core=core))
        obs = obs_to_torch(_synthetic_zobs_batch(batch=4, seed=5), torch.device("cpu"))
        (ml, wl), v, _ = net.forward_step(obs)
        loss = ml.mean() + wl.mean() + v.pow(2).mean()
        loss.backward()
        for name, mod in (
            ("self_enc", net.self_enc),
            ("grid_enc", net.grid_enc),
            ("entity_enc", net.entity_enc),
            ("fusion", net.fusion),
            ("head_move", net.head_move),
            ("head_weapon", net.head_weapon),
            ("head_value", net.head_value),
        ):
            grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
            assert grads and any(g.abs().sum().item() > 0 for g in grads), f"No gradient in {name} ({core})"


@pytest.mark.integration
def test_live_loz_env_to_controlnet_io_step() -> None:
    env = LozEnv(ScenarioTask(goal0_sanity_scenario("1_53s_0", max_decisions=10)))
    net = ControlNet(ModelConfig(core="gru"))
    net.eval()
    try:
        obs, _ = env.reset(seed=3)
        h = net.initial_hidden(1, device=torch.device("cpu"))
        for _ in range(5):
            t_obs = obs_to_torch(obs, torch.device("cpu"), add_batch_dim=True)
            act, lp, ent, val, h = net.act_step(t_obs, h)
            assert act.shape == (1, 2)
            assert torch.isfinite(lp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all()
            obs, _, term, trunc, _ = env.step(act[0].numpy())
            if term or trunc:
                break
    finally:
        env.close()
