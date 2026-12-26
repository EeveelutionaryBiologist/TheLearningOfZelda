"""Command-line runner for loz_harness throughput benchmarks and baseline evaluations."""
from __future__ import annotations

import argparse
import time
from typing import Sequence

import numpy as np

from .baselines import make_baseline
from .constants import FRAME_SKIP
from .scenario import goal0_sanity_scenario
from .task import EpisodeResult, Goal0CombatTask, ScenarioTask, Task
from .vec_env import MAX_RECOMMENDED_WORKERS, LozVecEnv


def run_benchmark(
    *,
    num_envs: int = 56,
    workers: int = 14,
    steps: int = 200,
    policy_spec: str = "uniform",
    state: str = "1_53s_0",
    render: bool = False,
    seed: int = 0,
) -> dict[str, float]:
    workers = min(workers, MAX_RECOMMENDED_WORKERS, num_envs)
    task = ScenarioTask(goal0_sanity_scenario(state=state))
    env = LozVecEnv(num_envs=num_envs, task=task, workers=workers, render=render, seed=seed)
    policy = make_baseline(policy_spec)
    policy.reset(num_envs, seed=seed)
    try:
        obs, _ = env.reset(seed=seed)
        # Warmup
        for _ in range(5):
            obs, *_ = env.step(policy.act(obs))

        t0 = time.perf_counter()
        episodes = 0
        for _ in range(steps):
            obs, _, _, _, info = env.step(policy.act(obs))
            episodes += int(np.sum(info["_result"]))
        dt = time.perf_counter() - t0
    finally:
        env.close()

    total_decisions = steps * num_envs
    dec_per_s = total_decisions / max(dt, 1e-9)
    nes_fps = dec_per_s * FRAME_SKIP
    return {
        "wall_s": dt,
        "num_envs": float(num_envs),
        "workers": float(workers),
        "steps": float(steps),
        "total_decisions": float(total_decisions),
        "decisions_per_s": dec_per_s,
        "nes_fps": nes_fps,
        "realtime_x": nes_fps / 60.0,
        "episodes_completed": float(episodes),
    }


def run_baseline_eval(
    *,
    task: Task,
    policy_spec: str,
    episodes: int = 100,
    num_envs: int = 28,
    workers: int = 14,
    seed: int = 0,
) -> dict[str, float]:
    workers = min(workers, MAX_RECOMMENDED_WORKERS, num_envs)
    env = LozVecEnv(num_envs=num_envs, task=task, workers=workers, seed=seed)
    policy = make_baseline(policy_spec)
    policy.reset(num_envs, seed=seed)
    finished: list[EpisodeResult] = []
    t0 = time.perf_counter()
    try:
        obs, _ = env.reset(seed=seed)
        while len(finished) < episodes:
            obs, _, _, _, info = env.step(policy.act(obs))
            for i in np.flatnonzero(info["_result"]):
                finished.append(info["result"][i])
                if len(finished) >= episodes:
                    break
    finally:
        env.close()
    dt = time.perf_counter() - t0

    n = len(finished)
    wins = sum(1 for r in finished if r.reason == "room_clear")
    deaths = sum(1 for r in finished if r.reason == "death")
    exits = sum(1 for r in finished if r.reason == "exited_room")
    timeouts = sum(1 for r in finished if r.reason == "time_limit")
    faults = sum(1 for r in finished if r.reason == "fault")
    dmg_in = float(np.mean([r.events.get("damage_taken", 0.0) for r in finished]))
    dmg_out = float(np.mean([r.events.get("damage_dealt", 0.0) for r in finished]))
    kills = float(np.mean([r.events.get("kills", 0.0) for r in finished]))
    med_s = float(np.median([r.play_frames / 60.0 for r in finished]))
    return {
        "episodes": float(n),
        "win_rate": wins / max(n, 1),
        "death_rate": deaths / max(n, 1),
        "exit_rate": exits / max(n, 1),
        "timeout_rate": timeouts / max(n, 1),
        "faults": float(faults),
        "median_play_s": med_s,
        "mean_dmg_in": dmg_in,
        "mean_dmg_out": dmg_out,
        "mean_kills": kills,
        "wall_s": dt,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loz-harness", description="Zelda 1 15 Hz RL harness CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench", help="Run multi-worker throughput benchmark")
    p_bench.add_argument("--envs", type=int, default=56)
    p_bench.add_argument("--workers", type=int, default=14)
    p_bench.add_argument("--steps", type=int, default=200)
    p_bench.add_argument("--policy", type=str, default="uniform")
    p_bench.add_argument("--state", type=str, default="1_53s_0")
    p_bench.add_argument("--render", action="store_true")
    p_bench.add_argument("--seed", type=int, default=0)

    p_eval = sub.add_parser("eval", help="Evaluate baseline policy on Goal 0 rooms")
    p_eval.add_argument("--suite", choices=["sanity", "goal0"], default="sanity")
    p_eval.add_argument("--state", type=str, default="1_53s_0")
    p_eval.add_argument("--policy", type=str, default="uniform")
    p_eval.add_argument("--episodes", type=int, default=100)
    p_eval.add_argument("--envs", type=int, default=28)
    p_eval.add_argument("--workers", type=int, default=14)
    p_eval.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.cmd == "bench":
        res = run_benchmark(
            num_envs=args.envs,
            workers=args.workers,
            steps=args.steps,
            policy_spec=args.policy,
            state=args.state,
            render=args.render,
            seed=args.seed,
        )
        print(
            f"[bench] envs={int(res['num_envs'])} workers={int(res['workers'])} "
            f"decisions={int(res['total_decisions'])} wall={res['wall_s']:.2f}s | "
            f"{res['decisions_per_s']:,.0f} dec/s ({res['nes_fps']:,.0f} NES FPS, "
            f"{res['realtime_x']:,.0f}x realtime) | eps={int(res['episodes_completed'])}"
        )
        return 0

    if args.cmd == "eval":
        task: Task = (
            Goal0CombatTask()
            if args.suite == "goal0"
            else ScenarioTask(goal0_sanity_scenario(state=args.state))
        )
        res = run_baseline_eval(
            task=task,
            policy_spec=args.policy,
            episodes=args.episodes,
            num_envs=args.envs,
            workers=args.workers,
            seed=args.seed,
        )
        print(
            f"[eval:{args.suite}] policy={args.policy} n={int(res['episodes'])} "
            f"win={100*res['win_rate']:.1f}% death={100*res['death_rate']:.1f}% "
            f"exit={100*res['exit_rate']:.1f}% timeout={100*res['timeout_rate']:.1f}% "
            f"faults={int(res['faults'])} | med={res['median_play_s']:.1f}s "
            f"dmg_in={res['mean_dmg_in']:.2f} dmg_out={res['mean_dmg_out']:.2f} "
            f"kills={res['mean_kills']:.2f} | wall={res['wall_s']:.2f}s"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
