"""Tests for recurrent PPO, M30-safe combat rewards, and no_damage truncation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from loz_agent import ModelConfig, PPOConfig, compute_gae, load_checkpoint_policy, train_ppo
from loz_harness import (
    EVENT_NAMES,
    Goal0CombatTask,
    LozVecEnv,
    PROBE_NAMES,
    ProbabilisticSelector,
    REASONS,
    RewardConfig,
    Stage0aTask,
    StepData,
    Columns,
    load_transcript,
    make_task,
    verify,
)


def test_compute_gae_masks_dummy_resets_and_blocks_cross_episode_leakage() -> None:
    # Episode 0 runs at t=0,1 (ends at t=1), t=2 is dummy NEXT_STEP autoreset (valid=False),
    # Episode 1 runs at t=3 (ongoing).
    rewards = np.array([[1.0], [2.0], [999.0], [5.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5], [100.0], [1.0]], dtype=np.float32)
    dones = np.array([[False], [True], [False], [False]], dtype=bool)
    valids = np.array([[True], [True], [False], [True]], dtype=bool)
    last_val = np.array([2.0], dtype=np.float32)

    adv, ret = compute_gae(rewards, values, dones, valids, last_val, gamma=0.9, gae_lambda=0.5)

    # t=3: delta = 5.0 + 0.9 * 2.0 - 1.0 = 5.8
    assert np.isclose(adv[3, 0], 5.8, atol=1e-5)
    # t=2: dummy autoreset must have exact zero advantage
    assert adv[2, 0] == 0.0
    # t=1: terminal -> next_non_term=0 -> delta = 2.0 - 0.5 = 1.5 (no leakage from t=2 or t=3)
    assert np.isclose(adv[1, 0], 1.5, atol=1e-5)
    # t=0: delta = 1.0 + 0.9 * 0.5 - 0.5 = 0.95; adv = 0.95 + 0.9 * 0.5 * 1.5 = 1.625
    assert np.isclose(adv[0, 0], 1.625, atol=1e-5)
    assert np.allclose(ret, adv + values)


def test_m30_reward_ordering_prevents_door_flee_exploit() -> None:
    rc = RewardConfig()
    task = make_task("stage0a_stalfos", reward_cfg=rc)

    def _eval_terminal(reason_name: str, dmg_taken: float = 0.0, hp_half: float = 4.0) -> float:
        task._prev_phi = np.zeros(1, dtype=np.float32)
        ev = np.zeros((1, len(EVENT_NAMES)), dtype=np.float32)
        ev[0, EVENT_NAMES.index("damage_taken")] = dmg_taken
        if reason_name == "exited_room":
            ev[0, EVENT_NAMES.index("exited_room")] = 1.0
        pr = np.zeros((1, len(PROBE_NAMES)), dtype=np.float32)
        pr[0, PROBE_NAMES.index("effective_enemy_hp")] = 0.0 if reason_name == "room_clear" else 10.0
        pr[0, PROBE_NAMES.index("initial_effective_hp")] = 10.0
        pr[0, PROBE_NAMES.index("health_half")] = hp_half
        pr[0, PROBE_NAMES.index("max_health_half")] = 6.0
        step = StepData(
            events=Columns(ev, EVENT_NAMES),
            probe=Columns(pr, PROBE_NAMES),
            terminated=np.array([reason_name in ("death", "room_clear", "exited_room")]),
            truncated=np.array([reason_name in ("time_limit", "no_damage")]),
            reason=np.array([REASONS.index(reason_name)], dtype=np.uint8),
            reset=np.array([False]),
        )
        return float(task.reward(step)[0])

    r_clear = _eval_terminal("room_clear", hp_half=4.0)
    r_exit = _eval_terminal("exited_room")
    r_death_instant = _eval_terminal("death", dmg_taken=1.0, hp_half=0.0)
    r_no_dmg = _eval_terminal("no_damage")

    assert r_clear > 5.0
    assert r_exit <= r_death_instant, f"exited_room ({r_exit}) must be <= instant death ({r_death_instant})"
    assert r_no_dmg <= r_death_instant, f"no_damage stall ({r_no_dmg}) must not outscore death ({r_death_instant})"


def test_probabilistic_selector_warmup_and_badness_prioritization() -> None:
    rng = np.random.default_rng(0)
    sel = ProbabilisticSelector(["easy_a", "easy_b", "hard_c"])

    # Warm-up must draw every key once in shuffled order before weighting
    seen = {sel.next(rng) for _ in range(3)}
    assert seen == {"easy_a", "easy_b", "hard_c"}

    # Record 50 easy wins on easy_a/easy_b (rate invariance: count shouldn't inflate weight!)
    for _ in range(50):
        sel.record("easy_a", success=True, health_lost=False)
        sel.record("easy_b", success=True, health_lost=False)
    for _ in range(10):
        sel.record("hard_c", success=False, health_lost=True)

    bw = sel.badness_weights()
    assert np.isclose(bw[0], 1.0, atol=1e-6)
    assert np.isclose(bw[1], 1.0, atol=1e-6)
    assert np.isclose(bw[2], 3.0, atol=1e-6)  # FAILURE_WEIGHT(2.0) * DAMAGE_WEIGHT(1.5)

    probs = sel.probabilities()
    # Hard room gets significantly higher sampling share, while easy rooms stay above uniform floor
    assert probs[2] > 0.50
    assert probs[0] > 0.15 and probs[1] > 0.15


@pytest.mark.integration
def test_live_adaptive_goal0_records_episodes() -> None:
    task = Goal0CombatTask(max_decisions=5, adaptive=True)
    assert task.selector is not None
    env = LozVecEnv(num_envs=2, task=task, workers=1, seed=0)
    try:
        env.reset(seed=0)
        for _ in range(12):
            env.step(np.zeros((2, 2), dtype=np.int64))
        assert task.selector._clock >= 2
    finally:
        env.close()


@pytest.mark.integration
def test_live_no_damage_truncation() -> None:
    task = Stage0aTask(states=("1_53s_0",), max_decisions=200, no_damage_decisions=5)
    env = LozVecEnv(num_envs=1, task=task, workers=1, seed=0)
    try:
        env.reset(seed=0)
        reasons = []
        for _ in range(10):
            _, _, _, trunc, info = env.step(np.array([[0, 0]], dtype=np.int64))
            if trunc[0]:
                reasons.append(REASONS[int(info["reason"][0])])
                break
        assert reasons == ["no_damage"]
    finally:
        env.close()


@pytest.mark.integration
def test_live_post_spawn_init_effective_hp_ratchets_correctly() -> None:
    """Spawn clouds have ObjHealth=0 at reset; PrivilegedTracker must ratchet initial_effective_hp once materialized."""
    from loz_harness.stepper import ZeldaSession

    sess = ZeldaSession(seed=0)
    # 3 Red Darknuts: 3.0 at ms=1 -> 12.0 once materialized
    out0 = sess.reset(state="3_5bs_0", health_half=6, max_containers=3, ram_overrides={"sword": 1})
    assert out0.privileged.probe[1] == 3.0
    out = out0
    for _ in range(12):
        out = sess.step_15hz(0, 0)
    eff_hp, init_hp = float(out.privileged.probe[0]), float(out.privileged.probe[1])
    assert eff_hp == 12.0
    assert init_hp == 12.0


@pytest.mark.integration
def test_live_train_ppo_mini_smoke(tmp_path: Path) -> None:
    ppo_cfg = PPOConfig(
        task="stage0a_stalfos",
        task_kwargs={"max_decisions": 30},
        num_envs=2,
        workers=1,
        seed=0,
        total_decisions=32,
        rollout_steps=16,
        seq_len=8,
        num_minibatches=2,
        update_epochs=1,
        out_dir=str(tmp_path),
        run_name="smoke_unit",
        save_every_updates=1,
        eval_every_updates=1,
        eval_episodes=2,
        eval_final_episodes=2,
        eval_record=1,
        eval_envs=2,
        eval_workers=1,
        progress_bar=False,
    )
    run_dir = train_ppo(ppo_cfg=ppo_cfg, model_cfg=ModelConfig(core="gru"))

    assert (run_dir / "config.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "checkpoints" / "latest.pt").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()

    # Checkpoint reloads cleanly into TorchPolicy
    pol = load_checkpoint_policy(run_dir / "checkpoints" / "best.pt", device="cpu", deterministic=True)
    assert pol.net.cfg.core == "gru"

    # Saved eval replay transcript passes deterministic verification
    summary_files = list((run_dir / "evals").glob("u*/stage0a_stalfos/summary.json"))
    assert len(summary_files) == 1
    summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
    assert summary["episodes"] == 2
    assert len(summary["recordings"]) == 1
    t = load_transcript(summary["recordings"][0])
    assert verify(t)["ok"] is True
