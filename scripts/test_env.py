"""
Stage 1 validation: compares PID and LQR classical baselines across all four
actuator fault scenarios. This is the "validate against a classical PID/LQR
controller" checkpoint from weeks 1-2 of the timeline.

Run from RL-control/ with: python scripts/test_env.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))

import numpy as np
import matplotlib.pyplot as plt
from attitude_env import AttitudeControlEnv
from baseline_controllers import PIDController, LQRController


def run_episode(ctrl, fault_type="nominal", fault_params=None, steps=300, seed=0, tau_max=0.05):
    env = AttitudeControlEnv(fault_type=fault_type, fault_params=fault_params,
                              max_steps=steps, tau_max=tau_max)
    obs, info = env.reset(seed=seed)
    ctrl.reset()

    att_errors = []
    for t in range(steps):
        torque = np.clip(ctrl(env.q_err, env.omega), -tau_max, tau_max)
        obs, reward, terminated, truncated, info = env.step(torque)
        att_errors.append(info["att_error"])
        if terminated:
            print(f"  [{fault_type}] terminated early at step {t} (spacecraft tumbling).")
            break
        if truncated:
            break

    return att_errors


if __name__ == "__main__":
    scenarios = {
        "nominal": None,
        "partial_loss": {"axis": 0, "factor": 0.4},
        "bias_drift": {"axis": 1, "rate": 0.001},
        "saturation": {"axis": 2, "cap": 0.015},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, (ctrl_name, ctrl_cls) in zip(axes, [("PID", PIDController), ("LQR", LQRController)]):
        for name, params in scenarios.items():
            ctrl = ctrl_cls()
            errors = run_episode(ctrl, fault_type=name, fault_params=params)
            ax.plot(errors, label=name)
            print(f"{ctrl_name:>4} | {name:<13}: final={errors[-1]:.4f} rad "
                  f"(started at {errors[0]:.4f} rad, {len(errors)} steps)")
        ax.set_title(f"{ctrl_name} baseline")
        ax.set_xlabel("Step")
        ax.grid(True)
        ax.legend()

    axes[0].set_ylabel("Attitude error (rad)")
    plt.tight_layout()
    plt.savefig("baseline_comparison.png")
    print("\nSaved plot to baseline_comparison.png -- "
          "LQR should generally settle faster/lower than PID, "
          "and bias_drift should show the largest gap between the two.")