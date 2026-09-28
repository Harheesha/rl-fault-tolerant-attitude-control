"""
Week 3: vectorize environment stepping across CPU cores and measure throughput.

Run from RL-control/ with: python scripts/benchmark_vectorization.py

IMPORTANT (Windows): AsyncVectorEnv spawns separate processes, so this script
MUST be run with the `if __name__ == "__main__":` guard below intact, or
Windows multiprocessing will fail / recursively re-launch itself.
"""
import sys
import os
import time
import multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))

import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from attitude_env import AttitudeControlEnv

# Cycle through your four actuator scenarios across the parallel workers, so a
# benchmark with e.g. 8 workers is already exercising all fault types at once,
# just like the real 32-run training campaign will.
FAULT_CYCLE = [
    ("nominal", None),
    ("partial_loss", {"axis": 0, "factor": 0.4}),
    ("bias_drift", {"axis": 1, "rate": 0.001}),
    ("saturation", {"axis": 2, "cap": 0.015}),
]


def make_env(fault_type, fault_params):
    """Returns a zero-argument factory function, as required by VectorEnv.
    Each worker process calls this once to build its own environment copy."""
    def _init():
        return AttitudeControlEnv(fault_type=fault_type, fault_params=fault_params)
    return _init


def benchmark(num_envs, target_steps=4000, use_async=True):
    env_fns = [make_env(*FAULT_CYCLE[i % len(FAULT_CYCLE)]) for i in range(num_envs)]
    VecCls = AsyncVectorEnv if use_async else SyncVectorEnv
    vec_env = VecCls(env_fns)

    obs, info = vec_env.reset(seed=list(range(num_envs)))
    action_space = vec_env.single_action_space

    total_steps = 0
    start = time.perf_counter()
    while total_steps < target_steps:
        actions = np.random.uniform(
            action_space.low, action_space.high,
            size=(num_envs, *action_space.shape)
        ).astype(np.float32)
        obs, rewards, terminated, truncated, infos = vec_env.step(actions)
        total_steps += num_envs  # each vec_env.step() advances every worker by 1 step

    elapsed = time.perf_counter() - start
    vec_env.close()
    return total_steps, elapsed, total_steps / elapsed


if __name__ == "__main__":
    n_cores = mp.cpu_count()
    print(f"Detected {n_cores} logical CPU cores on this machine.\n")

    worker_counts = [1, 2, 4, 8]
    worker_counts = [n for n in worker_counts if n <= n_cores] or [1]
    if n_cores not in worker_counts:
        worker_counts.append(n_cores)

    print(f"{'workers':>8} | {'steps/sec':>12} | {'est. time for 1.5M steps':>28}")
    print("-" * 55)
    for n in worker_counts:
        total, elapsed, sps = benchmark(n, target_steps=4000)
        est_minutes = 1_500_000 / sps / 60
        print(f"{n:>8} | {sps:>12.1f} | {est_minutes:>25.1f} min")