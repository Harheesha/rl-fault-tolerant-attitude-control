"""
Trains ONE PPO or SAC policy on ONE fault scenario with ONE seed.
This is the building block that run_campaign.py calls 32 times (2 algos x
4 fault scenarios x 4 seeds) to complete the full experimental matrix.

Usage:
    python scripts/train_single_run.py --algo PPO --fault bias_drift --seed 0
    python scripts/train_single_run.py --algo SAC --fault nominal --seed 3 --steps 100000

Requires: pip install stable-baselines3 torch
(torch is a large download -- expect several hundred MB)
"""
import sys
import os
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))

from attitude_env import AttitudeControlEnv
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

FAULT_SCENARIOS = {
    "nominal": None,
    "partial_loss": {"axis": 0, "factor": 0.4},
    "bias_drift": {"axis": 1, "rate": 0.001},
    "saturation": {"axis": 2, "cap": 0.015},
}

ALGO_CLASSES = {"PPO": PPO, "SAC": SAC}


def make_env(fault_type, fault_params, seed, rank):
    """Factory for one worker's environment copy, wrapped with Monitor so
    SB3 can log episode rewards/lengths automatically."""
    def _init():
        env = AttitudeControlEnv(fault_type=fault_type, fault_params=fault_params)
        env = Monitor(env)
        return env
    return _init


def train_one(algo_name, fault_type, seed, n_envs=4, total_steps=1_500_000,
              out_dir="runs"):
    if fault_type not in FAULT_SCENARIOS:
        raise ValueError(f"Unknown fault_type: {fault_type}")
    fault_params = FAULT_SCENARIOS[fault_type]

    # n_envs=4 matches the sweet spot found in the Week 3 vectorization
    # benchmark on this machine -- adjust if running on a different node
    # (e.g. OpenToken's higher-core-count instance).
    env_fns = [make_env(fault_type, fault_params, seed, i) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns)

    algo_cls = ALGO_CLASSES[algo_name]
    # Matches the proposal spec: compact MLP, 2 hidden layers, 256 units each,
    # well under 500k total parameters.
    policy_kwargs = dict(net_arch=[256, 256])

    model = algo_cls(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=seed,
        policy_kwargs=policy_kwargs,
    )

    run_name = f"{algo_name}_{fault_type}_seed{seed}"
    run_path = os.path.join(out_dir, run_name)
    os.makedirs(run_path, exist_ok=True)

    print(f"\n=== Starting {run_name} | {total_steps:,} steps | {n_envs} parallel envs ===")
    start = time.time()
    model.learn(total_timesteps=total_steps)
    elapsed = time.time() - start

    model_path = os.path.join(run_path, "model")
    model.save(model_path)
    vec_env.close()

    print(f"=== Finished {run_name} in {elapsed/60:.1f} min -- saved to {model_path}.zip ===\n")
    return run_path, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGO_CLASSES.keys()), required=True)
    parser.add_argument("--fault", choices=list(FAULT_SCENARIOS.keys()), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--out_dir", type=str, default="runs")
    args = parser.parse_args()

    train_one(args.algo, args.fault, args.seed,
              n_envs=args.n_envs, total_steps=args.steps, out_dir=args.out_dir)