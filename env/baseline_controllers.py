"""
Classical control baselines for the attitude control environment: PID and LQR.
These are the reference controllers your RL policies (PPO/SAC) get compared against.
"""
import numpy as np
from scipy.linalg import solve_continuous_are


class PIDController:
    """Quaternion-feedback PID. Adds an integral term on top of the Stage-1
    PD sanity check to reject constant/slowly-drifting disturbances
    (e.g. the bias_drift fault) that a pure PD law cannot fully cancel."""

    def __init__(self, kp=0.3, ki=0.02, kd=0.05, dt=0.05, integral_limit=0.5):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = np.zeros(3)

    def reset(self):
        self.integral = np.zeros(3)

    def __call__(self, q_err, omega):
        q_vec = q_err[1:4]
        if q_err[0] < 0:
            q_vec = -q_vec  # shortest-path convention
        self.integral += q_vec * self.dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        torque = -self.kp * q_vec - self.ki * self.integral - self.kd * omega
        return torque


class LQRController:
    """LQR gain computed on the small-angle-linearized attitude error dynamics.

    State x = [q_vec_err (3), omega (3)]
    Linearized model near equilibrium (q_vec_err ~ 0, omega ~ 0):
        q_vec_dot ~= 0.5 * omega                 (small-angle kinematics)
        omega_dot ~= I_inv @ u                   (drops the omega x I*omega
                                                    nonlinear term, negligible
                                                    near equilibrium)
    Solves the continuous algebraic Riccati equation for gain K, then applies
    u = -K x. Tune Q (state cost) and R (control cost) to trade off pointing
    accuracy against control effort / torque saturation.
    """

    def __init__(self, inertia_diag=(0.05, 0.06, 0.04), Q=None, R=None):
        I = np.diag(inertia_diag)
        I_inv = np.linalg.inv(I)

        A = np.zeros((6, 6))
        A[0:3, 3:6] = 0.5 * np.eye(3)
        B = np.zeros((6, 3))
        B[3:6, :] = I_inv

        Q = np.diag([10, 10, 10, 1, 1, 1]) if Q is None else Q
        R = np.diag([1, 1, 1]) if R is None else R

        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.inv(R) @ B.T @ P

    def reset(self):
        pass  # LQR is a static gain, no internal state to reset

    def __call__(self, q_err, omega):
        q_vec = q_err[1:4]
        if q_err[0] < 0:
            q_vec = -q_vec
        x = np.concatenate([q_vec, omega])
        return -self.K @ x