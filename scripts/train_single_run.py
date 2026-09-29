"""
Trains ONE PPO or SAC policy on ONE fault configuration with ONE seed.

Two training modes:
  --fault <name>    Specialist mode (original behavior): trains on a single
                     fixed fault type for the whole run. This is the
                     "which algorithm learns a better specialist controller
                     per fault" experiment.
  --fault mixed      Generalist mode (new): trains on a MixedFaultAttitudeEnv
                     that samples a different fault at every episode reset
                     from {nominal, partial_loss, bias_drift, saturation}.
                     This is REQUIRED if you want the stuck_actuator
                     zero-shot generalization test to mean anything -- a
                     specialist trained on one fault was never asked to be
                     robust to others, so testing it on stuck_actuator
                     doesn't answer a generalization question.

stuck_actuator is intentionally never in FAULT_SCENARIOS or the mixed
pool -- it is held out entirely for scripts/evaluate.py to test
zero-shot generalization on trained policies.

Usage:
    python scripts/train_single_run.py --algo PPO --fault bias_drift --seed 0
    python scripts/train_single_run.py --algo SAC --fault mixed --seed 0
    python scripts/train_single_run.py --algo PPO --fault nominal --seed 3 \
        --steps 100000 --no_health_flags

Requires: pip install stable-baselines3 torch
"""
import sys
import os
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))

from attitude_env import AttitudeControlEnv, MixedFaultAttitudeEnv
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

FAULT_SCENARIOS = {
    "nominal": None,
    "partial_loss": {"axis": 0, "factor": 0.4},
    "bias_drift": {"axis": 1, "rate": 0.001},
    "saturation": {"axis": 2, "cap": 0.015},
}

# Held out from training entirely -- evaluate.py uses this for the
# zero-shot generalization test. Do not add this to FAULT_SCENARIOS.
HELD_OUT_SCENARIOS = {
    "stuck_actuator": {"axis": 0},
}

ALGO_CLASSES = {"PPO": PPO, "SAC": SAC}


def make_env(fault_type, fault_params, include_health_flags):
    """Factory for one worker's environment copy, wrapped with Monitor so
    SB3 can log episode rewards/lengths automatically."""
    def _init():
        if fault_type == "mixed":
            pool = [(name, params) for name, params in FAULT_SCENARIOS.items()]
            env = MixedFaultAttitudeEnv(fault_pool=pool, include_health_flags=include_health_flags)
        else:
            env = AttitudeControlEnv(fault_type=fault_type, fault_params=fault_params,
                                      include_health_flags=include_health_flags)
        env = Monitor(env)
        return env
    return _init


def train_one(algo_name, fault_type, seed, n_envs=4, total_steps=1_500_000,
              out_dir="runs", include_health_flags=True):
    if fault_type != "mixed" and fault_type not in FAULT_SCENARIOS:
        raise ValueError(f"Unknown fault_type: {fault_type}")
    fault_params = FAULT_SCENARIOS.get(fault_type)

    env_fns = [make_env(fault_type, fault_params, include_health_flags) for _ in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns)

    algo_cls = ALGO_CLASSES[algo_name]
    # Matched architecture across PPO and SAC -- do not hand-tune
    # differently, or the algorithm comparison is no longer fair.
    policy_kwargs = dict(net_arch=[256, 256])

    model = algo_cls(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=seed,
        policy_kwargs=policy_kwargs,
    )

    tag = "hidden" if not include_health_flags else "aware"
    run_name = f"{algo_name}_{fault_type}_{tag}_seed{seed}"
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
    parser.add_argument("--fault", choices=list(FAULT_SCENARIOS.keys()) + ["mixed"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--out_dir", type=str, default="runs")
    parser.add_argument("--no_health_flags", action="store_true",
                         help="Drop actuator health flags from the observation "
                              "so the policy must infer faults from dynamics alone.")
    args = parser.parse_args()

    train_one(args.algo, args.fault, args.seed,
              n_envs=args.n_envs, total_steps=args.steps, out_dir=args.out_dir,
              include_health_flags=not args.no_health_flags)