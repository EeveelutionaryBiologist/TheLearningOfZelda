"""Recurrent sequence-chunked PPO trainer & evaluator for The Learning of Zelda (`loz_agent.ppo`).

Mirrors ``TrainingOfTheAgent/src/bota_agent/ppo.py`` adapted to ``zobs_v1`` and ``LozVecEnv``:
  - Sequence-chunked truncated BPTT (`rollout_steps` split into `seq_len` chunks with stored initial GRU state).
  - Exact `NEXT_STEP` autoreset handling: dummy reset transitions (`info["reset"] == True`) are masked out of
    GAE, policy loss, value loss, and entropy, and GRU hidden state is zeroed right before each episode's step 0.
  - Exact truncation bootstrapping: `no_damage` always bootstraps `V(s', h')`; `time_limit` bootstraps when
    `reward_cfg.timeout_penalty == 0.0` (never leaks GAE across episode boundaries).
  - Hardware headroom enforced by default: `workers=14` (>=1 core free on 16C/32T) and `vram_headroom_gb=4.0`.
  - Saves `config.json`, `metrics.jsonl`, periodic + `latest.pt` + `best.pt` checkpoints, and fixed-seed evals
    with playable v1 replay JSON transcripts (including NES APU sound via `loz-harness view`).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from loz_harness import (
    EVENT_NAMES,
    FRAME_SKIP,
    LozVecEnv,
    REASONS,
)
from loz_harness.constants import REASON_NO_DAMAGE, REASON_TIME_LIMIT
from loz_harness.replay import save_transcript
from loz_harness.task import CombatTaskBase, RewardConfig, make_reward_config, make_task

from .model import (
    ControlNet,
    ModelConfig,
    ZOBS_MODEL_KEYS,
    configure_device,
    obs_to_torch,
)

EXITED_ROOM_EVENT_IDX = EVENT_NAMES.index("exited_room")


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters and runtime settings for recurrent PPO."""

    # Task & environment
    task: str = "stage0a_stalfos"
    task_kwargs: dict[str, Any] = field(default_factory=dict)
    num_envs: int = 112               # 14 workers x 8 envs (sweet spot on 7950X3D + RTX 4090)
    workers: int = 14                 # keeps >=1 full core free on 16-core / 32-thread CPU
    seed: int = 0
    vram_headroom_gb: float = 4.0

    # Rollout & PPO schedule
    total_decisions: int = 300_000    # 300k valid decisions (~1.2M NES frames @ 15 Hz)
    rollout_steps: int = 128          # decisions per env per update (112 x 128 = 14,336 dec/update)
    seq_len: int = 32                 # truncated BPTT chunk length (must divide rollout_steps)
    num_minibatches: int = 8          # chunks per update / 8
    update_epochs: int = 4
    gamma: float = 0.996
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_end: float = 5e-5
    anneal_lr: bool = True
    clip_coef: float = 0.2
    vf_clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_end: float = 0.005
    anneal_ent: bool = True
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Logging, checkpointing & periodic evaluation
    out_dir: str = "runs/train"
    run_name: str | None = None
    save_every_updates: int = 10
    eval_every_updates: int = 10
    eval_tasks: tuple[str, ...] = ()  # empty -> evaluates on `task`
    eval_episodes: int = 100
    eval_final_episodes: int = 200
    eval_record: int = 8
    eval_deterministic: bool = False
    eval_envs: int = 56
    eval_workers: int = 14
    eval_seed: int = 10_000           # disjoint from training seeds (triforce M27)
    log_every_updates: int = 1
    progress_bar: bool = True
    init_weights: str | None = None
    resume: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    valids: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute masked GAE advantages and returns over ``(T, N)`` rollout buffers.

    ``valids[t, i] == False`` marks a dummy ``NEXT_STEP`` autoreset step (never part of an episode).
    Truncation bootstrapping must already be folded into ``rewards[t, i] += gamma * V(s')`` with ``dones[t, i] = True``.
    """
    t_steps, n_envs = rewards.shape
    adv = np.zeros((t_steps, n_envs), dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)
    for t in range(t_steps - 1, -1, -1):
        next_val = last_value if t == t_steps - 1 else values[t + 1]
        next_non_term = 1.0 - dones[t].astype(np.float32)
        delta = rewards[t] + gamma * next_val * next_non_term - values[t]
        last_gae = np.where(valids[t], delta + gamma * gae_lambda * next_non_term * last_gae, 0.0).astype(np.float32)
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def save_checkpoint(
    path: Path,
    *,
    net: ControlNet,
    optimizer: torch.optim.Optimizer,
    ppo_cfg: PPOConfig,
    reward_cfg: RewardConfig,
    update: int,
    global_decisions: int,
    env_describe: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": 1,
        "model_state": net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_cfg": net.cfg.to_dict(),
        "ppo_cfg": ppo_cfg.to_dict(),
        "reward_cfg": reward_cfg.to_dict(),
        "update": int(update),
        "global_decisions": int(global_decisions),
        "env_describe": env_describe,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=False)


class TorchPolicy:
    """Stateful vectorized wrapper around ``ControlNet`` for evaluation and replay generation."""

    def __init__(
        self,
        net: ControlNet,
        *,
        device: torch.device,
        deterministic: bool = False,
        seed: int = 0,
        name: str = "controlnet",
    ) -> None:
        self.net = net
        self.device = device
        self.deterministic = bool(deterministic)
        self.name = str(name)
        self._seed = int(seed)
        self._hidden: torch.Tensor | None = None

    def reset(self, num_envs: int) -> None:
        self._hidden = self.net.initial_hidden(num_envs, device=self.device)
        torch.manual_seed(self._seed)

    def reset_mask(self, mask: np.ndarray) -> None:
        if self._hidden is not None and bool(mask.any()):
            idx = np.flatnonzero(mask)
            self._hidden = self._hidden.clone()
            self._hidden[:, idx, :] = 0.0

    @torch.no_grad()
    def act(self, obs: Mapping[str, np.ndarray]) -> np.ndarray:
        t_obs = obs_to_torch(obs, self.device)
        act_t, _, _, _, next_h = self.net.act_step(t_obs, self._hidden, deterministic=self.deterministic)
        self._hidden = next_h
        return act_t.cpu().numpy()


def load_checkpoint_policy(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
    deterministic: bool = False,
    seed: int = 0,
    vram_headroom_gb: float = 4.0,
) -> TorchPolicy:
    dev = configure_device(device, vram_headroom_gb=vram_headroom_gb)
    ckpt = load_checkpoint(path, device=dev)
    net = ControlNet(ModelConfig(**ckpt["model_cfg"])).to(dev)
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    label = f"ckpt:{Path(path).stem}" + (":det" if deterministic else "")
    return TorchPolicy(net, device=dev, deterministic=deterministic, seed=seed, name=label)


def _slice_obs_np(obs: Mapping[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in obs.items()}


def _summarize_episodes(results: Sequence[Any]) -> dict[str, Any]:
    n = max(1, len(results))
    wins = [r for r in results if bool(r.success)]
    hitless_wins = [r for r in wins if float(r.events.get("damage_taken", 0.0)) <= 1e-6]
    win_secs = sorted(r.play_frames / 60.0 for r in wins)
    return {
        "episodes": len(results),
        "win_rate": float(len(wins) / n),
        "hitless_rate": float(len(hitless_wins) / n),
        "death_rate": float(sum(1 for r in results if r.reason == "death") / n),
        "exit_rate": float(sum(1 for r in results if r.reason == "exited_room") / n),
        "timeout_rate": float(sum(1 for r in results if r.reason == "time_limit") / n),
        "no_damage_rate": float(sum(1 for r in results if r.reason == "no_damage") / n),
        "faults": int(sum(1 for r in results if r.reason == "fault")),
        "return_mean": float(np.mean([r.total_reward for r in results])) if results else 0.0,
        "secs_mean": float(np.mean([r.play_frames / 60.0 for r in results])) if results else 0.0,
        "win_med_s": float(np.median(win_secs)) if win_secs else None,
        "dmg_in_mean": float(np.mean([r.events.get("damage_taken", 0.0) for r in results])) if results else 0.0,
        "dmg_out_mean": float(np.mean([r.events.get("damage_dealt", 0.0) for r in results])) if results else 0.0,
        "kills_mean": float(np.mean([r.events.get("kills", 0.0) for r in results])) if results else 0.0,
        "whiffs_mean": float(np.mean([r.events.get("sword_whiffs", 0.0) for r in results])) if results else 0.0,
    }


def evaluate_policy(
    net: ControlNet,
    device: torch.device,
    task: CombatTaskBase,
    *,
    episodes: int,
    num_envs: int = 56,
    workers: int = 14,
    seed: int = 10_000,
    deterministic: bool = False,
    record: int = 0,
    recordings_dir: Path | None = None,
    label: str = "eval",
) -> dict[str, Any]:
    """Run fixed-seed vectorized evaluation with per-archetype breakdown and optional v1 replays."""
    was_training = net.training
    net.eval()
    n_envs = min(max(1, int(num_envs)), max(1, int(episodes)))
    n_workers = min(max(1, int(workers)), n_envs)
    env = LozVecEnv(
        num_envs=n_envs,
        task=task,
        workers=n_workers,
        record=record > 0,
        seed=seed,
    )
    policy = TorchPolicy(net, device=device, deterministic=deterministic, seed=seed, name=label)
    reset_h_on_room = bool(net.cfg.reset_hidden_on_room)
    results: list[Any] = []
    saved_paths: list[str] = []
    saved_by_arch: dict[str, int] = {}
    resolved = getattr(task, "_resolved", None)
    if resolved is not None:
        n_arch = max(1, len(resolved))
    else:
        n_arch = max(1, int(getattr(task, "num_archetypes", 1)))
    max_per_arch = max(1, math.ceil(record / n_arch)) if n_arch > 1 else record
    if record > 0 and recordings_dir is not None:
        recordings_dir.mkdir(parents=True, exist_ok=True)
    try:
        obs, _ = env.reset(seed=seed)
        policy.reset(n_envs)
        while len(results) < episodes:
            actions = policy.act(obs)
            obs, _, _, _, info = env.step(actions)
            was_reset = info["reset"]
            room_entered = was_reset | (info["events"][:, EXITED_ROOM_EVENT_IDX] > 0.5)
            policy.reset_mask(room_entered if reset_h_on_room else was_reset)
            if "_result" in info:
                for i in np.flatnonzero(info["_result"]):
                    if len(results) >= episodes:
                        break
                    res = info["result"][i]
                    results.append(res)
                    if record > 0 and recordings_dir is not None and len(saved_paths) < record:
                        arch = str(res.scenario.get("archetype", "custom"))
                        remaining_eps = episodes - len(results)
                        remaining_slots = record - len(saved_paths)
                        allow_overflow = remaining_eps < remaining_slots
                        if saved_by_arch.get(arch, 0) < max_per_arch or allow_overflow:
                            t = env.transcript(int(i), policy_name=label)
                            enemy = str(res.scenario.get("primary_enemy", "room"))
                            fname = f"ep_{len(saved_paths):03d}_{arch}_{enemy}_{res.reason}_s{res.seed}.json"
                            saved = save_transcript(t, recordings_dir / fname)
                            saved_paths.append(str(saved))
                            saved_by_arch[arch] = saved_by_arch.get(arch, 0) + 1
    finally:
        env.close()
        if was_training:
            net.train()

    by_arch_raw: dict[str, list[Any]] = {}
    by_enemy_raw: dict[str, list[Any]] = {}
    for r in results:
        arch = str(r.scenario.get("archetype", "custom"))
        enemy = str(r.scenario.get("primary_enemy", "unknown"))
        by_arch_raw.setdefault(arch, []).append(r)
        by_enemy_raw.setdefault(enemy, []).append(r)

    summary = _summarize_episodes(results)
    summary["seed"] = int(seed)
    summary["deterministic"] = bool(deterministic)
    summary["by_archetype"] = {k: _summarize_episodes(v) for k, v in sorted(by_arch_raw.items())}
    summary["by_enemy"] = {k: _summarize_episodes(v) for k, v in sorted(by_enemy_raw.items())}
    summary["recordings"] = saved_paths
    return summary


def train_ppo(
    ppo_cfg: PPOConfig | None = None,
    model_cfg: ModelConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    task: CombatTaskBase | None = None,
) -> Path:
    """Run recurrent PPO training and return the run output directory."""
    cfg = ppo_cfg or PPOConfig()
    if cfg.rollout_steps % cfg.seq_len != 0:
        raise ValueError(f"rollout_steps ({cfg.rollout_steps}) must be divisible by seq_len ({cfg.seq_len})")

    r_cfg = reward_cfg or RewardConfig(gamma=cfg.gamma)
    if abs(r_cfg.gamma - cfg.gamma) > 1e-6:
        raise ValueError(f"reward_cfg.gamma ({r_cfg.gamma}) must match ppo_cfg.gamma ({cfg.gamma})")

    if cfg.init_weights and cfg.resume:
        raise ValueError("Cannot specify both `init_weights` and `resume`.")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = configure_device(None, vram_headroom_gb=cfg.vram_headroom_gb)

    train_task = task or make_task(cfg.task, reward_cfg=r_cfg, **cfg.task_kwargs)
    env = LozVecEnv(
        num_envs=cfg.num_envs,
        task=train_task,
        workers=cfg.workers,
        seed=cfg.seed,
    )

    pbar: Any = None
    try:
        ckpt: dict[str, Any] | None = None
        if cfg.resume:
            ckpt = load_checkpoint(cfg.resume, device=device)
        elif cfg.init_weights:
            ckpt = load_checkpoint(cfg.init_weights, device=device)

        if model_cfg is not None:
            m_cfg = model_cfg
        elif ckpt is not None and "model_cfg" in ckpt:
            m_cfg = ModelConfig(**ckpt["model_cfg"])
        else:
            m_cfg = ModelConfig()

        net = ControlNet(m_cfg).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

        start_update = 0
        global_decisions = 0
        if cfg.resume:
            assert ckpt is not None
            net.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_update = int(ckpt.get("update", 0))
            global_decisions = int(ckpt.get("global_decisions", 0))
        elif cfg.init_weights:
            assert ckpt is not None
            net.load_state_dict(ckpt["model_state"])

        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_tag = cfg.run_name or f"{cfg.task}-{m_cfg.core}-{stamp}"
        run_dir = Path(cfg.out_dir) / run_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = run_dir / "checkpoints"
        eval_dir = run_dir / "evals"

        env_desc = env.describe()
        config_doc = {
            "git_commit": _git_head(),
            "device": str(device),
            "params": net.parameter_breakdown(),
            "ppo": cfg.to_dict(),
            "model": m_cfg.to_dict(),
            "reward": r_cfg.to_dict(),
            "env": env_desc,
        }
        (run_dir / "config.json").write_text(json.dumps(config_doc, indent=2, default=str) + "\n", encoding="utf-8")

        T, N, L = cfg.rollout_steps, cfg.num_envs, cfg.seq_len
        n_chunks = T // L
        total_chunks = n_chunks * N
        if total_chunks < cfg.num_minibatches:
            raise ValueError(f"total_chunks ({total_chunks}) < num_minibatches ({cfg.num_minibatches})")

        obs_keys = list(ZOBS_MODEL_KEYS)
        obs, _ = env.reset(seed=cfg.seed)

        obs_buf = {k: np.empty((T, *obs[k].shape), dtype=obs[k].dtype) for k in obs_keys}
        actions_buf = np.empty((T, N, 2), dtype=np.int64)
        logp_buf = np.empty((T, N), dtype=np.float32)
        values_buf = np.empty((T, N), dtype=np.float32)
        rewards_buf = np.empty((T, N), dtype=np.float32)
        dones_buf = np.empty((T, N), dtype=bool)
        valids_buf = np.empty((T, N), dtype=bool)
        resets_buf = np.empty((T, N), dtype=bool)
        chunk_h0 = (
            torch.zeros((n_chunks, 1, N, m_cfg.d_trunk), dtype=torch.float32, device=device)
            if m_cfg.core == "gru"
            else None
        )

        reset_h_on_room = bool(m_cfg.reset_hidden_on_room)
        bootstrap_timeout = r_cfg.timeout_penalty == 0.0
        bootstrap_no_damage = r_cfg.no_damage_penalty == 0.0
        h = net.initial_hidden(N, device=device)
        is_reset_obs = np.ones(N, dtype=bool)

        recent_eps: deque[dict[str, Any]] = deque(maxlen=400)
        num_updates = max(1, math.ceil((cfg.total_decisions - global_decisions) / (T * N)))
        best_eval_score = -1.0
        eval_task_names = cfg.eval_tasks if cfg.eval_tasks else (cfg.task,)
        t_train0 = time.perf_counter()

        metrics_path = run_dir / "metrics.jsonl"
        init_note = f" init={cfg.init_weights}" if cfg.init_weights else (f" resume={cfg.resume}" if cfg.resume else "")
        print(
            f"[PPO] run={run_tag} device={device} params={net.parameter_breakdown()['total']:,} "
            f"envs={N} workers={cfg.workers} T={T} L={L} updates={num_updates} target_dec={cfg.total_decisions:,}{init_note}",
            flush=True,
        )

        pbar = tqdm(
            range(1, num_updates + 1),
            total=num_updates,
            desc=run_tag,
            unit="upd",
            dynamic_ncols=True,
            disable=None if cfg.progress_bar else True,
        )
        for rel_u in pbar:
            update = start_update + rel_u
            frac = min(1.0, global_decisions / max(1, cfg.total_decisions))
            cur_lr = cfg.lr + (cfg.lr_end - cfg.lr) * frac if cfg.anneal_lr else cfg.lr
            cur_ent = cfg.ent_coef + (cfg.ent_coef_end - cfg.ent_coef) * frac if cfg.anneal_ent else cfg.ent_coef
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # ---- 1. Collect rollout (T steps across N envs) ----
            net.eval()
            t_roll0 = time.perf_counter()
            step_faults = 0
            for t in range(T):
                if chunk_h0 is not None and (t % L == 0):
                    assert h is not None
                    chunk_h0[t // L].copy_(h)

                for k in obs_keys:
                    obs_buf[k][t] = obs[k]
                resets_buf[t] = is_reset_obs

                t_obs = obs_to_torch(obs, device)
                act_t, lp_t, _, val_t, next_h = net.act_step(t_obs, h)
                act_np = act_t.cpu().numpy()

                next_obs, rew, term, trunc, info = env.step(act_np)
                was_reset = info["reset"]
                valid = ~was_reset
                room_entered = was_reset | (info["events"][:, EXITED_ROOM_EVENT_IDX] > 0.5)

                actions_buf[t] = act_np
                logp_buf[t] = lp_t.cpu().numpy()
                values_buf[t] = val_t.cpu().numpy()
                rewards_buf[t] = rew
                valids_buf[t] = valid

                # Truncation bootstrapping on unpenalized truncations only
                trunc_boot = valid & trunc & (
                    (bootstrap_no_damage & (info["reason"] == REASON_NO_DAMAGE))
                    | (bootstrap_timeout & (info["reason"] == REASON_TIME_LIMIT))
                )
                if trunc_boot.any():
                    b_idx = np.flatnonzero(trunc_boot)
                    b_obs = obs_to_torch(_slice_obs_np(next_obs, b_idx), device)
                    b_h = next_h[:, b_idx] if next_h is not None else None
                    if reset_h_on_room and b_h is not None and room_entered[b_idx].any():
                        b_h = b_h.clone()
                        b_h[:, room_entered[b_idx], :] = 0.0
                    with torch.no_grad():
                        _, b_val, _ = net.forward_step(b_obs, b_h)
                    rewards_buf[t, b_idx] += cfg.gamma * b_val.cpu().numpy()

                dones_buf[t] = valid & (term | trunc)

                h_reset_mask = (was_reset | room_entered) if reset_h_on_room else was_reset
                if h_reset_mask.any() and next_h is not None:
                    r_idx = np.flatnonzero(h_reset_mask)
                    next_h = next_h.clone()
                    next_h[:, r_idx, :] = 0.0
                is_reset_obs = h_reset_mask.copy()
                h = next_h
                obs = next_obs

                if "_result" in info:
                    for i in np.flatnonzero(info["_result"]):
                        res = info["result"][i]
                        if res.reason == "fault":
                            step_faults += 1
                        recent_eps.append({
                            "success": bool(res.success),
                            "hitless": bool(res.success) and float(res.events.get("damage_taken", 0.0)) <= 1e-6,
                            "death": res.reason == "death",
                            "exit": res.reason == "exited_room",
                            "timeout": res.reason == "time_limit",
                            "no_damage": res.reason == "no_damage",
                            "ret": float(res.total_reward),
                            "secs": float(res.play_frames / 60.0),
                            "dmg_in": float(res.events.get("damage_taken", 0.0)),
                            "dmg_out": float(res.events.get("damage_dealt", 0.0)),
                            "kills": float(res.events.get("kills", 0.0)),
                            "whiffs": float(res.events.get("sword_whiffs", 0.0)),
                        })

            roll_secs = time.perf_counter() - t_roll0
            valid_decisions = int(valids_buf.sum())
            global_decisions += valid_decisions

            # Bootstrap value at end of rollout for ongoing episodes
            with torch.no_grad():
                last_obs_t = obs_to_torch(obs, device)
                _, last_val_t, _ = net.forward_step(last_obs_t, h)
                last_val = last_val_t.cpu().numpy()

            adv_np, ret_np = compute_gae(
                rewards_buf, values_buf, dones_buf, valids_buf, last_val, cfg.gamma, cfg.gae_lambda
            )
            valid_adv = adv_np[valids_buf]
            adv_mean = float(valid_adv.mean()) if len(valid_adv) else 0.0
            adv_std = float(valid_adv.std()) if len(valid_adv) else 1.0
            adv_norm = (adv_np - adv_mean) / (adv_std + 1e-8)

            y_true = ret_np[valids_buf]
            y_pred = values_buf[valids_buf]
            var_y = float(np.var(y_true)) if len(y_true) else 0.0
            explained_var = float(1.0 - np.var(y_true - y_pred) / var_y) if var_y > 1e-8 else 0.0

            # ---- 2. Sequence-chunked PPO update ----
            def _to_chunks(arr: np.ndarray) -> np.ndarray:
                sh = arr.shape[2:]
                return (
                    arr.reshape(n_chunks, L, N, *sh)
                    .transpose(0, 2, 1, *range(3, 3 + len(sh)))
                    .reshape(total_chunks, L, *sh)
                )

            c_obs = {k: _to_chunks(obs_buf[k]) for k in obs_keys}
            c_act = _to_chunks(actions_buf)
            c_lp = _to_chunks(logp_buf)
            c_val = _to_chunks(values_buf)
            c_adv = _to_chunks(adv_norm)
            c_ret = _to_chunks(ret_np)
            c_valid = _to_chunks(valids_buf)
            c_reset = _to_chunks(resets_buf)
            c_h0 = (
                chunk_h0.permute(1, 0, 2, 3).reshape(1, total_chunks, m_cfg.d_trunk)
                if chunk_h0 is not None
                else None
            )

            net.train()
            t_upd0 = time.perf_counter()
            pg_losses, v_losses, entropies, kls, clipfracs, gnorms = [], [], [], [], [], []
            chunk_idx = np.arange(total_chunks)
            mb_size = total_chunks // cfg.num_minibatches

            stop_early = False
            for _ in range(cfg.update_epochs):
                np.random.shuffle(chunk_idx)
                for start in range(0, total_chunks, mb_size):
                    mb = chunk_idx[start : start + mb_size]
                    if len(mb) == 0:
                        continue
                    mb_obs: dict[str, torch.Tensor] = {}
                    for k in obs_keys:
                        arr = np.ascontiguousarray(np.swapaxes(c_obs[k][mb], 0, 1))
                        t_arr = torch.from_numpy(arr)
                        if k.endswith("_mask") or k.startswith("allow_"):
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.bool, non_blocking=True)
                        elif arr.dtype == np.uint8:
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.uint8, non_blocking=True)
                        else:
                            mb_obs[k] = t_arr.to(device=device, dtype=torch.float32, non_blocking=True)

                    mb_act = torch.from_numpy(np.ascontiguousarray(c_act[mb].swapaxes(0, 1))).to(
                        device, non_blocking=True
                    )
                    mb_old_lp = torch.from_numpy(np.ascontiguousarray(c_lp[mb].swapaxes(0, 1))).to(
                        device, non_blocking=True
                    )
                    mb_old_v = torch.from_numpy(np.ascontiguousarray(c_val[mb].swapaxes(0, 1))).to(
                        device, non_blocking=True
                    )
                    mb_adv = torch.from_numpy(np.ascontiguousarray(c_adv[mb].swapaxes(0, 1))).to(
                        device, non_blocking=True
                    )
                    mb_ret = torch.from_numpy(np.ascontiguousarray(c_ret[mb].swapaxes(0, 1))).to(
                        device, non_blocking=True
                    )
                    mb_valid = torch.from_numpy(np.ascontiguousarray(c_valid[mb].swapaxes(0, 1))).to(
                        device, dtype=torch.float32, non_blocking=True
                    )
                    mb_reset = torch.from_numpy(np.ascontiguousarray(c_reset[mb].swapaxes(0, 1))).to(
                        device, dtype=torch.bool, non_blocking=True
                    )
                    mb_h0 = c_h0[:, mb, :].contiguous() if c_h0 is not None else None

                    denom = mb_valid.sum().clamp(min=1.0)
                    new_lp, ent, new_v = net.evaluate_actions(
                        mb_obs,
                        mb_act,
                        hidden0=mb_h0,
                        resets_seq=mb_reset,
                    )

                    log_ratio = new_lp - mb_old_lp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * mb_valid).sum() / denom
                        clipfrac = (((ratio - 1.0).abs() > cfg.clip_coef).float() * mb_valid).sum() / denom

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = (torch.maximum(pg1, pg2) * mb_valid).sum() / denom

                    if cfg.vf_clip_coef > 0:
                        v_unclipped = (new_v - mb_ret) ** 2
                        v_clipped = mb_old_v + (new_v - mb_old_v).clamp(-cfg.vf_clip_coef, cfg.vf_clip_coef)
                        v_loss = 0.5 * (torch.maximum(v_unclipped, (v_clipped - mb_ret) ** 2) * mb_valid).sum() / denom
                    else:
                        v_loss = 0.5 * (((new_v - mb_ret) ** 2) * mb_valid).sum() / denom

                    ent_mean = (ent * mb_valid).sum() / denom
                    loss = pg_loss + cfg.vf_coef * v_loss - cur_ent * ent_mean

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = float(nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm).item())
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_mean.item()))
                    kls.append(float(approx_kl.item()))
                    clipfracs.append(float(clipfrac.item()))
                    gnorms.append(gn)

                    if cfg.target_kl is not None and float(approx_kl.item()) > cfg.target_kl:
                        stop_early = True
                        break
                if stop_early:
                    break

            upd_secs = time.perf_counter() - t_upd0
            total_secs = time.perf_counter() - t_train0
            step_secs = roll_secs + upd_secs
            dec_per_sec = valid_decisions / max(step_secs, 1e-6)

            ep_stats: dict[str, float] = {}
            if recent_eps:
                ep_stats = {
                    "ep_n": float(len(recent_eps)),
                    "win_rate": float(np.mean([e["success"] for e in recent_eps])),
                    "hitless_rate": float(np.mean([e["hitless"] for e in recent_eps])),
                    "death_rate": float(np.mean([e["death"] for e in recent_eps])),
                    "exit_rate": float(np.mean([e["exit"] for e in recent_eps])),
                    "timeout_rate": float(np.mean([e["timeout"] for e in recent_eps])),
                    "return_mean": float(np.mean([e["ret"] for e in recent_eps])),
                    "secs_mean": float(np.mean([e["secs"] for e in recent_eps])),
                    "dmg_in_mean": float(np.mean([e["dmg_in"] for e in recent_eps])),
                    "dmg_out_mean": float(np.mean([e["dmg_out"] for e in recent_eps])),
                    "kills_mean": float(np.mean([e["kills"] for e in recent_eps])),
                    "whiffs_mean": float(np.mean([e["whiffs"] for e in recent_eps])),
                }

            row: dict[str, Any] = {
                "update": update,
                "decisions": global_decisions,
                "frames": global_decisions * FRAME_SKIP,
                "wall_secs": round(total_secs, 2),
                "roll_secs": round(roll_secs, 3),
                "upd_secs": round(upd_secs, 3),
                "dec_per_sec": round(dec_per_sec, 1),
                "frames_per_sec": round(dec_per_sec * FRAME_SKIP, 1),
                "lr": cur_lr,
                "ent_coef": cur_ent,
                "pg_loss": float(np.mean(pg_losses)),
                "v_loss": float(np.mean(v_losses)),
                "entropy": float(np.mean(entropies)),
                "approx_kl": float(np.mean(kls)),
                "clipfrac": float(np.mean(clipfracs)),
                "grad_norm": float(np.mean(gnorms)),
                "explained_var": explained_var,
                "faults": step_faults,
                "vram_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0,
                **ep_stats,
            }

            # ---- 3. Periodic checkpointing & evaluation ----
            is_last = rel_u == num_updates
            if cfg.save_every_updates > 0 and (rel_u % cfg.save_every_updates == 0 or is_last):
                save_checkpoint(
                    ckpt_dir / f"ckpt_u{update:04d}.pt",
                    net=net,
                    optimizer=optimizer,
                    ppo_cfg=cfg,
                    reward_cfg=r_cfg,
                    update=update,
                    global_decisions=global_decisions,
                    env_describe=env_desc,
                )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    net=net,
                    optimizer=optimizer,
                    ppo_cfg=cfg,
                    reward_cfg=r_cfg,
                    update=update,
                    global_decisions=global_decisions,
                    env_describe=env_desc,
                )

            if cfg.eval_every_updates > 0 and (rel_u % cfg.eval_every_updates == 0 or is_last):
                ev_eps = cfg.eval_final_episodes if is_last else cfg.eval_episodes
                ev_out = eval_dir / f"u{update:04d}"
                ev_out.mkdir(parents=True, exist_ok=True)
                ev_map: dict[str, dict[str, Any]] = {}
                for t_idx, t_name in enumerate(eval_task_names):
                    t_kwargs = dict(cfg.task_kwargs) if t_name == cfg.task else {}
                    # Always evaluate on the stationary (non-adaptive) task distribution!
                    t_kwargs.pop("adaptive", None)
                    ev_task = make_task(t_name, reward_cfg=r_cfg, **t_kwargs)
                    ev_sum = evaluate_policy(
                        net,
                        device,
                        ev_task,
                        episodes=ev_eps,
                        num_envs=cfg.eval_envs,
                        workers=cfg.eval_workers,
                        seed=cfg.eval_seed + t_idx * 10_000,
                        deterministic=cfg.eval_deterministic,
                        record=cfg.eval_record,
                        recordings_dir=ev_out / t_name / "recordings",
                        label=f"{run_tag}:u{update}",
                    )
                    (ev_out / t_name).mkdir(parents=True, exist_ok=True)
                    (ev_out / t_name / "summary.json").write_text(
                        json.dumps(ev_sum, indent=2) + "\n", encoding="utf-8"
                    )
                    ev_map[t_name] = {
                        "win": ev_sum["win_rate"],
                        "hitless": ev_sum["hitless_rate"],
                        "death": ev_sum["death_rate"],
                        "exit": ev_sum["exit_rate"],
                        "timeout": ev_sum["timeout_rate"],
                        "no_damage": ev_sum["no_damage_rate"],
                        "dmg_in": ev_sum["dmg_in_mean"],
                        "kills": ev_sum["kills_mean"],
                        "whiffs": ev_sum["whiffs_mean"],
                        "win_med_s": ev_sum["win_med_s"],
                        "by_archetype": {
                            ak: {
                                "n": av["episodes"],
                                "win": av["win_rate"],
                                "hitless": av["hitless_rate"],
                                "dmg_in": av["dmg_in_mean"],
                                "death": av["death_rate"],
                                "exit": av["exit_rate"],
                            }
                            for ak, av in ev_sum.get("by_archetype", {}).items()
                        },
                    }
                row["eval"] = ev_map
                selector = getattr(train_task, "selector", None)
                if selector is not None:
                    row["adaptive_top5"] = [
                        {"room": rk, "badness": round(b, 3), "prob": round(p, 4)}
                        for rk, b, p in selector.top_weights(5)
                    ]
                mean_win = float(np.mean([v["win"] for v in ev_map.values()]))
                if mean_win >= best_eval_score:
                    best_eval_score = mean_win
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        net=net,
                        optimizer=optimizer,
                        ppo_cfg=cfg,
                        reward_cfg=r_cfg,
                        update=update,
                        global_decisions=global_decisions,
                        env_describe=env_desc,
                        extra={"eval": ev_map},
                    )

            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            if not pbar.disable:
                pf: dict[str, str] = {
                    "dec": f"{global_decisions / 1e6:.2f}M",
                    "sps": f"{dec_per_sec / 1e3:.1f}k/s",
                    "ent": f"{row['entropy']:.2f}",
                }
                if "win_rate" in row:
                    pf["win"] = f"{100 * row['win_rate']:.0f}%"
                    pf["exit"] = f"{100 * row['exit_rate']:.0f}%"
                    pf["ret"] = f"{row['return_mean']:+.2f}"
                pbar.set_postfix(pf, refresh=False)

            should_log = (
                ("eval" in row or is_last)
                if not pbar.disable
                else (cfg.log_every_updates > 0 and (rel_u % cfg.log_every_updates == 0 or is_last or "eval" in row))
            )
            if should_log:
                win_s = (
                    f"win={100 * row['win_rate']:5.1f}% die={100 * row['death_rate']:4.1f}% "
                    f"exit={100 * row['exit_rate']:4.1f}% ret={row['return_mean']:+5.2f} "
                    f"kills={row['kills_mean']:.2f}"
                    if "win_rate" in row
                    else "warming up"
                )
                ev_s = ""
                if "eval" in row:
                    parts = []
                    for k, v in row["eval"].items():
                        s = (
                            f"{k}:win={100 * v['win']:.1f}%,hit0={100 * v['hitless']:.1f}%,"
                            f"dmg={v['dmg_in']:.2f},exit={100 * v['exit']:.1f}%"
                        )
                        ba = v.get("by_archetype", {})
                        if len(ba) > 1:
                            def _short_arch(ak: str) -> str:
                                head = ak.split("_")[0]
                                return head if (len(head) == 2 and head[0] == "B" and head[1].isdigit()) else ak
                            b_str = " ".join(f"{_short_arch(bk)}={100 * bv['win']:.0f}%" for bk, bv in ba.items())
                            s += f" [{b_str}]"
                        parts.append(s)
                    ev_s = " | EVAL " + " ".join(parts)
                line = (
                    f"[u{update:04d} dec={global_decisions:8,d}] {dec_per_sec:6.0f} dec/s "
                    f"(roll {roll_secs:.2f}s upd {upd_secs:.2f}s) | {win_s} | "
                    f"ent={row['entropy']:.2f} kl={row['approx_kl']:.4f} ev={explained_var:+.2f}{ev_s}"
                )
                if not pbar.disable:
                    tqdm.write(line)
                else:
                    print(line, flush=True)

        return run_dir
    finally:
        if pbar is not None:
            pbar.close()
        env.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="loz-train", description="Recurrent PPO trainer for The Learning of Zelda")
    p.add_argument("--task", default="stage0a_stalfos", help="Task name (stage0a_stalfos, stage0a_goriya, stage0a_stalfos_goriya, goal0)")
    p.add_argument("--core", default="gru", choices=("gru", "mlp"))
    p.add_argument("--total-decisions", type=int, default=300_000)
    p.add_argument("--num-envs", type=int, default=112)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.005)
    p.add_argument("--gamma", type=float, default=0.996)
    p.add_argument("--max-decisions", type=int, default=0, help="Override episode max_decisions (0 = task default)")
    p.add_argument("--no-damage-decisions", type=int, default=0, help="Optional no_damage stall limit (0 = off)")
    p.add_argument("--adaptive", action="store_true", help="Enable triforce ProbabilisticSelector adaptive room sampling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="runs/train")
    p.add_argument("--run-name", default=None)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-tasks", nargs="+", default=None, help="Eval task names (default: training task)")
    p.add_argument("--eval-seed", type=int, default=10_000, help="Base disjoint eval seed")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-final-episodes", type=int, default=200)
    p.add_argument("--eval-record", type=int, default=8)
    p.add_argument("--eval-deterministic", action="store_true")
    p.add_argument("--reward-preset", default="v2", choices=("v2", "v3"))
    p.add_argument("--dmg-penalty", type=float, default=None)
    p.add_argument("--clear-hp-bonus", type=float, default=None)
    p.add_argument("--hitless-bonus", type=float, default=None)
    p.add_argument("--exit-penalty", type=float, default=None)
    p.add_argument("--timeout-penalty", type=float, default=None)
    p.add_argument("--no-damage-penalty", type=float, default=None)
    p.add_argument("--hp-potential-scale", type=float, default=None)
    p.add_argument("--init-weights", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--no-progress", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    task_kwargs: dict[str, Any] = {}
    if args.max_decisions > 0:
        task_kwargs["max_decisions"] = args.max_decisions
    if args.no_damage_decisions > 0:
        task_kwargs["no_damage_decisions"] = args.no_damage_decisions
    if args.adaptive:
        task_kwargs["adaptive"] = True

    ppo_cfg = PPOConfig(
        task=args.task,
        task_kwargs=task_kwargs,
        num_envs=args.num_envs,
        workers=args.workers,
        seed=args.seed,
        total_decisions=args.total_decisions,
        rollout_steps=args.rollout_steps,
        seq_len=args.seq_len,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        gamma=args.gamma,
        lr=args.lr,
        lr_end=args.lr_end,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        out_dir=args.out_dir,
        run_name=args.run_name,
        save_every_updates=args.save_every,
        eval_every_updates=args.eval_every,
        eval_tasks=tuple(args.eval_tasks) if args.eval_tasks else (),
        eval_seed=args.eval_seed,
        eval_episodes=args.eval_episodes,
        eval_final_episodes=args.eval_final_episodes,
        eval_record=args.eval_record,
        eval_deterministic=args.eval_deterministic,
        init_weights=args.init_weights,
        resume=args.resume,
        progress_bar=not args.no_progress,
    )
    model_cfg = ModelConfig(core=args.core)
    reward_cfg = make_reward_config(
        args.reward_preset,
        gamma=args.gamma,
        damage_taken_penalty=args.dmg_penalty,
        clear_hp_bonus=args.clear_hp_bonus,
        hitless_bonus=args.hitless_bonus,
        exited_room_penalty=args.exit_penalty,
        timeout_penalty=args.timeout_penalty,
        no_damage_penalty=args.no_damage_penalty,
        hp_potential_scale=args.hp_potential_scale,
    )
    run_dir = train_ppo(ppo_cfg=ppo_cfg, model_cfg=model_cfg, reward_cfg=reward_cfg)
    print(f"[PPO] Done -> {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
