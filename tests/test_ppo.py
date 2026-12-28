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
    assert "hitless_rate" in summary
    assert "whiffs_mean" in summary
    assert len(summary["recordings"]) == 1
    t = load_transcript(summary["recordings"][0])
    assert verify(t)["ok"] is True


def test_reward_v3_hitless_bonus_and_m30_symmetry() -> None:
    from loz_harness.task import make_reward_config

    rc = make_reward_config("v3")
    task = make_task("stage0a_stalfos", reward_cfg=rc)

    def _step(reason_name: str, dmg_taken: float = 0.0, reset: bool = False, hp_half: float = 4.0) -> float:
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
            reset=np.array([reset]),
        )
        return float(task.reward(step)[0])

    # Episode 1: clean hitless clear gets +hitless_bonus
    _step("none", reset=True)
    r_hitless = _step("room_clear", dmg_taken=0.0, hp_half=4.0)

    # Episode 2: takes 1 dmg mid-episode, then clears at same HP -> must NOT get hitless_bonus
    _step("none", reset=True)
    _step("none", dmg_taken=1.0, hp_half=4.0)
    r_damaged = _step("room_clear", dmg_taken=0.0, hp_half=4.0)
    assert np.isclose(r_hitless - r_damaged, rc.hitless_bonus, atol=1e-5)

    # M30 ordering for v3: exit & no_damage & timeout <= death (even after 4 half-hearts lost)
    _step("none", reset=True)
    r_exit = _step("exited_room")
    _step("none", reset=True)
    r_no_dmg = _step("no_damage")
    _step("none", reset=True)
    r_death_1 = _step("death", dmg_taken=1.0, hp_half=0.0)
    assert r_exit <= r_death_1
    assert r_no_dmg <= r_death_1
    assert -(rc.exited_room_penalty) <= -(rc.death_penalty + 4.0 * rc.damage_taken_penalty)


def test_aquamentus_mixed_task_weapon_modes() -> None:
    task = make_task("stage0a_aquamentus_mixed")
    rng = np.random.default_rng(7)
    modes = set()
    for i in range(60):
        sc = task.scenario(rng, 0, i)
        modes.add(sc.archetype)
        assert sc.state is not None and sc.state.startswith("1_35")
        if sc.archetype == "aq_bow":
            assert sc.ram_overrides["bow"] == 1 and sc.ram_overrides["arrows"] == 1
            assert sc.initial_intent.allow_b_item is True and sc.initial_intent.equip_b_item == "bow"
        elif sc.archetype == "aq_bomb":
            assert sc.ram_overrides["bombs"] == 4
            assert sc.initial_intent.allow_bombs is True and sc.initial_intent.equip_b_item == "bomb"
        else:
            assert sc.initial_intent.allow_b_item is False and sc.initial_intent.allow_bombs is False
    assert modes == {"aq_melee", "aq_bow", "aq_bomb"}


@pytest.mark.integration
def test_single_archetype_eval_saves_all_requested_replays(tmp_path: Path) -> None:
    from loz_agent.model import ControlNet
    from loz_agent.ppo import evaluate_policy
    import torch

    net = ControlNet(ModelConfig(core="gru"))
    task = make_task("stage0a_stalfos", max_decisions=10)
    summary = evaluate_policy(
        net,
        torch.device("cpu"),
        task,
        episodes=6,
        num_envs=2,
        workers=1,
        seed=123,
        record=5,
        recordings_dir=tmp_path / "rec",
    )
    assert len(summary["recordings"]) == 5
    assert "hitless_rate" in summary and "whiffs_mean" in summary


def test_l1_combat_and_goal0_l1_focus_tasks() -> None:
    l1 = make_task("l1_combat", adaptive=True)
    assert l1.selector is not None
    assert len(l1._resolved) == 7
    rng = np.random.default_rng(42)
    seen_arch = set()
    sub_full = 0
    for i in range(400):
        sc = l1.scenario(rng, 0, i)
        seen_arch.add(sc.archetype)
        assert sc.max_containers == 3
        assert sc.ram_overrides["sword"] == 1
        assert sc.health_half is not None and 2 <= sc.health_half <= 6
        if sc.health_half < 6:
            sub_full += 1
        if sc.archetype == "L1_aquamentus_bow":
            assert sc.initial_intent.equip_b_item == "bow" and sc.initial_intent.allow_b_item is True
        elif sc.archetype == "L1_aquamentus_melee":
            assert sc.initial_intent.allow_b_item is False and sc.initial_intent.allow_bombs is False
    assert len(seen_arch) == 7
    assert 0.72 <= (sub_full / 400.0) <= 0.88

    mix = make_task("goal0_l1_focus", adaptive=True)
    assert mix.selector is not None
    assert len(mix._resolved) == 12  # 7 L1 + 5 Goal0 buckets


@pytest.mark.integration
def test_nav_l1_and_multi_intent_tasks_and_goal_reached() -> None:
    from loz_harness.intent import Intent, IntentMode
    from loz_harness.scenario import Scenario

    nav = make_task("nav_l1", adaptive=True)
    assert nav.selector is not None
    assert len(nav._resolved) == 5
    rng = np.random.default_rng(99)
    seen = set()
    for i in range(150):
        sc = nav.scenario(rng, 0, i)
        seen.add(sc.archetype)
        assert "goal_reached" in sc.end_on
        assert sc.initial_intent.mode in (IntentMode.GOTO_POINT, IntentMode.EXIT_EDGE)
    assert seen == {"nav_goto_empty", "nav_goto_contested", "nav_goto_cave", "nav_exit_empty", "nav_exit_contested"}

    # Live check: walking West out of 0_77c with EXIT_EDGE("W") triggers goal_reached!
    sc_exit = Scenario(
        name="test_exit_w",
        state="0_77c_0",
        health_half=6,
        max_containers=3,
        max_decisions=80,
        end_on=("death", "goal_reached", "exited_room"),
        initial_intent=Intent.exit_edge("W", allow_b_item=False, allow_bombs=False),
    )

    class _FixedNav(Stage0aTask):
        def scenario(self, rng: np.random.Generator, env_index: int, episode_index: int) -> Scenario:
            return sc_exit

    env = LozVecEnv(num_envs=1, task=_FixedNav(), workers=1, seed=0)
    try:
        obs, info = env.reset(seed=0)
        assert float(info["probe"][0, PROBE_NAMES.index("nav_mode")]) == 1.0
        assert float(info["probe"][0, PROBE_NAMES.index("goal_val")]) > 0.0
        got_reason = None
        for step_i in range(80):
            # 0_77c spawns right below the cave wall at (64, 77); walk South to West gap (~y=140), then West
            mv = 2 if step_i < 10 else 3  # MOVE_S then MOVE_W
            _, _, term, trunc, info = env.step(np.array([[mv, 0]], dtype=np.int64))
            if term[0] or trunc[0]:
                got_reason = REASONS[int(info["reason"][0])]
                break
        assert got_reason == "goal_reached"
    finally:
        env.close()

    mi = make_task("multi_intent_l1", adaptive=True)
    modes = {mi.scenario(rng, 0, i).initial_intent.mode for i in range(60)}
    assert IntentMode.COMBAT in modes and IntentMode.GOTO_POINT in modes and IntentMode.EXIT_EDGE in modes


def test_dodongo_effective_hp_and_l2_l3_tasks() -> None:
    from loz_harness.constants import ADDR_DODONGO_BOMB_HITS, ADDR_OBJ_ID, ADDR_OBJ_STUN_TIMER, ENEMY_DODONGO2
    from loz_harness.obs import compute_effective_enemy_hp

    ram = np.zeros(0x2800, dtype=np.uint8)
    ram[ADDR_OBJ_ID + 1] = ENEMY_DODONGO2
    assert compute_effective_enemy_hp(ram)[0] == 2.0
    ram[ADDR_DODONGO_BOMB_HITS + 1] = 1
    assert compute_effective_enemy_hp(ram)[0] == 1.0
    ram[ADDR_DODONGO_BOMB_HITS + 1] = 2
    assert compute_effective_enemy_hp(ram)[0] == 0.5
    ram[ADDR_DODONGO_BOMB_HITS + 1] = 0
    ram[ADDR_OBJ_STUN_TIMER + 1] = 30
    assert compute_effective_enemy_hp(ram)[0] == 1.0

    l23 = make_task("l2_l3_combat", adaptive=True)
    assert l23.selector is not None and len(l23._resolved) == 7
    rng = np.random.default_rng(123)
    seen = set()
    l3_white = 0
    l3_total = 0
    for i in range(300):
        sc = l23.scenario(rng, 0, i)
        seen.add(sc.archetype)
        if sc.archetype == "L2_dodongo":
            assert sc.initial_intent.allow_bombs is True and sc.ram_overrides["bombs"] >= 4
        if sc.archetype.startswith("L3_"):
            l3_total += 1
            if sc.ram_overrides["sword"] == 2:
                l3_white += 1
    assert len(seen) == 7
    assert 0.70 <= (l3_white / max(1, l3_total)) <= 0.95

    focus = make_task("l2_l3_focus", adaptive=True)
    arches = {focus.scenario(rng, 0, i).archetype.split("_")[0] for i in range(120)}
    assert {"L2", "L3", "L1", "nav"}.issubset(arches)
