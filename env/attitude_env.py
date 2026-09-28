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

    Observation (16 dims):
        error quaternion (4) + body angular velocity (3)
        + reference angular rate (3) + previous torque (3)
        + actuator health flags (3)

    Action (3 dims):
        reaction-wheel torque commands in [-tau_max, tau_max]

    Fault modes (set `fault_type` at construction or via env.fault_type):
        "nominal"      - no degradation
        "partial_loss" - effectiveness scaling factor < 1 on one axis
        "bias_drift"   - slowly growing constant torque offset
        "saturation"   - commanded torque clipped below tau_max
    """

    metadata = {"render_modes": []}

    def __init__(self, dt=0.05, max_steps=400, tau_max=0.05,
                 inertia=None, fault_type="nominal", fault_params=None):
        super().__init__()
        self.dt = dt
        self.max_steps = max_steps
        self.tau_max = tau_max
        self.I = np.diag(inertia) if inertia is not None else np.diag([0.05, 0.06, 0.04])
        self.I_inv = np.linalg.inv(self.I)

        self.fault_type = fault_type
        self.fault_params = fault_params or {}

        high = np.array([1, 1, 1, 1,                      # error quaternion
                          10, 10, 10,                      # body angular velocity
                          5, 5, 5,                          # reference angular rate
                          tau_max, tau_max, tau_max,        # previous torque
                          1, 1, 1], dtype=np.float32)       # actuator health flags
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=-tau_max, high=tau_max, shape=(3,), dtype=np.float32)

        self._step_count = 0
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

        obs = self._get_obs(health=np.ones(3, dtype=np.float32))
        return obs, {}

    def _get_obs(self, health):
        return np.concatenate([
            self.q_err.astype(np.float32),
            self.omega.astype(np.float32),
            self.omega_ref.astype(np.float32),
            self.prev_torque.astype(np.float32),
            health.astype(np.float32),
        ])

    def step(self, action):
        action = np.clip(action, -self.tau_max, self.tau_max)
        torque, health = self._apply_fault(action, self._sim_time)

        def deriv(q, w):
            return self._dynamics(q, w, torque)

        # RK4 integration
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

        terminated = bool(att_error > 3.0)   # tumbling out of control -> end episode
        truncated = bool(self._step_count >= self.max_steps)

        obs = self._get_obs(health)
        info = {"att_error": att_error, "health": health}
        return obs, reward, terminated, truncated, info