import numpy as np
import gymnasium as gym
from gymnasium import spaces


def quat_mult(q1, q2):
    """Hamilton product of two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_normalize(q):
    return q / np.linalg.norm(q)


class AttitudeControlEnv(gym.Env):
    """
    Spacecraft three-axis attitude control environment.

    Observation (16 or 13 dims, see `include_health_flags`):
        error quaternion (4) + body angular velocity (3)
        + reference angular rate (3) + previous torque (3)
        + actuator health flags (3, optional)

    Action (3 dims):
        reaction-wheel torque commands in [-tau_max, tau_max]

    Fault modes (set `fault_type` at construction or via env.fault_type):
        "nominal"        - no degradation
        "partial_loss"   - effectiveness scaling factor < 1 on one axis
        "bias_drift"     - slowly growing constant torque offset
        "saturation"     - commanded torque clipped below tau_max
        "stuck_actuator" - HELD-OUT fault for generalization testing only.
                            Wheel freezes at the torque commanded on the
                            very first step of the episode and ignores
                            every command after that. Never appears in
                            FAULT_SCENARIOS used for training.

    Safety constraint tracking:
        Every step, `info` reports whether the current state violates the
        mission-level safety envelope (pointing error beyond
        `pointing_threshold`, or angular rate beyond `rate_threshold` on
        any axis), plus a severity score (how far past threshold). This
        is the primary evaluation signal for the paper -- aggregate these
        per-episode in scripts/evaluate.py rather than relying on reward
        curves alone.

    `include_health_flags` (default True, preserves original behavior):
        When False, the last 3 observation dims (actuator health) are
        dropped, so the policy must infer degradation from dynamics alone
        instead of being told which axis/how much is faulted. Run both
        variants if the paper wants to distinguish "fault-aware" from
        "hidden fault" robustness claims.
    """

    metadata = {"render_modes": []}

    def __init__(self, dt=0.05, max_steps=400, tau_max=0.05,
                 inertia=None, fault_type="nominal", fault_params=None,
                 include_health_flags=True,
                 pointing_threshold=0.0873,   # ~5 deg, radians
                 rate_threshold=0.2):         # rad/s
        super().__init__()
        self.dt = dt
        self.max_steps = max_steps
        self.tau_max = tau_max
        self.I = np.diag(inertia) if inertia is not None else np.diag([0.05, 0.06, 0.04])
        self.I_inv = np.linalg.inv(self.I)

        self.fault_type = fault_type
        self.fault_params = fault_params or {}
        self.include_health_flags = include_health_flags
        self.pointing_threshold = pointing_threshold
        self.rate_threshold = rate_threshold

        obs_dim = 13 + (3 if include_health_flags else 0)
        high_list = [1, 1, 1, 1,                    # error quaternion
                     10, 10, 10,                     # body angular velocity
                     5, 5, 5,                         # reference angular rate
                     tau_max, tau_max, tau_max]       # previous torque
        if include_health_flags:
            high_list += [1, 1, 1]                    # actuator health flags
        high = np.array(high_list, dtype=np.float32)
        assert len(high) == obs_dim
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=-tau_max, high=tau_max, shape=(3,), dtype=np.float32)

        self._step_count = 0
        self._stuck_torque = None
        self._in_violation_streak = 0
        self.rng = np.random.default_rng()

    def _apply_fault(self, action, t):
        """Injects the configured actuator fault and returns (effective_torque, health_flags)."""
        health = np.ones(3, dtype=np.float32)
        torque = np.array(action, dtype=np.float64)

        if self.fault_type == "nominal":
            pass

        elif self.fault_type == "partial_loss":
            axis = self.fault_params.get("axis", 0)
            factor = self.fault_params.get("factor", 0.5)
            torque[axis] *= factor
            health[axis] = factor

        elif self.fault_type == "bias_drift":
            axis = self.fault_params.get("axis", 0)
            rate = self.fault_params.get("rate", 0.0005)
            bias = rate * t
            torque[axis] += bias
            health[axis] = max(0.0, 1.0 - abs(bias) / self.tau_max)

        elif self.fault_type == "saturation":
            axis = self.fault_params.get("axis", 0)
            cap = self.fault_params.get("cap", 0.3 * self.tau_max)
            torque[axis] = np.clip(torque[axis], -cap, cap)
            health[axis] = cap / self.tau_max

        elif self.fault_type == "stuck_actuator":
            axis = self.fault_params.get("axis", 0)
            if self._stuck_torque is None:
                self._stuck_torque = torque[axis]
            torque[axis] = self._stuck_torque
            health[axis] = 0.0

        else:
            raise ValueError(f"Unknown fault_type: {self.fault_type}")

        torque = np.clip(torque, -self.tau_max, self.tau_max)
        return torque, health

    def _dynamics(self, q, omega, torque):
        """Quaternion kinematics + Euler rigid-body equation."""
        omega_quat = np.array([0.0, *omega])
        q_dot = 0.5 * quat_mult(q, omega_quat)
        omega_dot = self.I_inv @ (torque - np.cross(omega, self.I @ omega))
        return q_dot, omega_dot

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        axis = self.rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = self.rng.uniform(0.2, 0.8)
        self.q_err = quat_normalize(np.array([np.cos(angle/2), *(np.sin(angle/2) * axis)]))
        self.omega = self.rng.uniform(-0.05, 0.05, size=3)
        self.omega_ref = np.zeros(3)
        self.prev_torque = np.zeros(3)
        self._step_count = 0
        self._sim_time = 0.0
        self._stuck_torque = None
        self._in_violation_streak = 0

        obs = self._get_obs(health=np.ones(3, dtype=np.float32))
        return obs, {}

    def _get_obs(self, health):
        parts = [
            self.q_err.astype(np.float32),
            self.omega.astype(np.float32),
            self.omega_ref.astype(np.float32),
            self.prev_torque.astype(np.float32),
        ]
        if self.include_health_flags:
            parts.append(health.astype(np.float32))
        return np.concatenate(parts)

    def step(self, action):
        action = np.clip(action, -self.tau_max, self.tau_max)
        torque, health = self._apply_fault(action, self._sim_time)

        def deriv(q, w):
            return self._dynamics(q, w, torque)

        q, w = self.q_err, self.omega
        k1q, k1w = deriv(q, w)
        k2q, k2w = deriv(quat_normalize(q + 0.5*self.dt*k1q), w + 0.5*self.dt*k1w)
        k3q, k3w = deriv(quat_normalize(q + 0.5*self.dt*k2q), w + 0.5*self.dt*k2w)
        k4q, k4w = deriv(quat_normalize(q + self.dt*k3q), w + self.dt*k3w)

        self.q_err = quat_normalize(q + (self.dt/6.0)*(k1q + 2*k2q + 2*k3q + k4q))
        self.omega = w + (self.dt/6.0)*(k1w + 2*k2w + 2*k3w + k4w)
        self.prev_torque = torque
        self._sim_time += self.dt
        self._step_count += 1

        att_error = 2 * np.arccos(np.clip(abs(self.q_err[0]), -1.0, 1.0))
        reward = -(att_error**2) - 0.01*np.sum(self.omega**2) - 0.001*np.sum(torque**2)

        pointing_violation = bool(att_error > self.pointing_threshold)
        rate_violation = bool(np.any(np.abs(self.omega) > self.rate_threshold))
        in_violation = pointing_violation or rate_violation
        pointing_excess = max(0.0, att_error - self.pointing_threshold)
        rate_excess = max(0.0, float(np.max(np.abs(self.omega))) - self.rate_threshold)
        severity = float(pointing_excess + rate_excess)

        if in_violation:
            self._in_violation_streak = 0
        else:
            self._in_violation_streak += 1
        recovered = self._in_violation_streak >= 10

        terminated = bool(att_error > 3.0)
        truncated = bool(self._step_count >= self.max_steps)

        obs = self._get_obs(health)
        info = {
            "att_error": att_error,
            "health": health,
            "violation": in_violation,
            "pointing_violation": pointing_violation,
            "rate_violation": rate_violation,
            "severity": severity,
            "recovered": recovered,
            "step": self._step_count,
        }
        return obs, reward, terminated, truncated, info


class MixedFaultAttitudeEnv(AttitudeControlEnv):
    """
    Same dynamics as AttitudeControlEnv, but at every reset() samples one
    fault configuration uniformly at random from `fault_pool` (a list of
    (fault_type, fault_params) tuples). Training a single policy on this
    wrapper -- rather than one policy per fault via AttitudeControlEnv --
    is what makes the stuck_actuator zero-shot evaluation a genuine
    generalization test instead of an interpolation between fault-specific
    specialists.
    """

    def __init__(self, fault_pool, **kwargs):
        self.fault_pool = fault_pool
        first_type, first_params = fault_pool[0]
        super().__init__(fault_type=first_type, fault_params=first_params, **kwargs)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        idx = int(self.rng.integers(0, len(self.fault_pool)))
        self.fault_type, self.fault_params = self.fault_pool[idx]
        self._stuck_torque = None
        info["sampled_fault_type"] = self.fault_type
        return obs, info