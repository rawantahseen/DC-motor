"""DC motor model and discrete-time speed controllers (PID, LQR + integrator, LQG).

Plant (armature-controlled permanent-magnet DC motor)
    state        x = [i (A), w (rad/s)]
    input        V   (volts, limited to +/- VMAX)
    disturbance  tau_L (N*m, load torque)

        L  di/dt = V - R i - Ke w
        J  dw/dt = Kt i - b w - tau_L

The plant is discretised exactly (zero-order hold) at sample time TS.  All controllers run at
the same sample time and saturate their output at +/- VMAX.  The motor parameters in NOMINAL
are plausible values for a small 12 V motor; they are not taken from a datasheet.
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

TS = 0.0005          # controller / sample time (s)
VMAX = 12.0          # supply limit (V)

NOMINAL = dict(R=1.2, L=2e-3, Kt=0.05, Ke=0.05, J=2e-4, b=1e-4)


def cont_matrices(p):
    A = np.array([[-p["R"] / p["L"], -p["Ke"] / p["L"]],
                  [p["Kt"] / p["J"], -p["b"] / p["J"]]])
    B = np.array([[1.0 / p["L"]], [0.0]])
    E = np.array([[0.0], [-1.0 / p["J"]]])
    return A, B, E


def discretize(p, ts=TS):
    """Exact zero-order-hold discretisation with inputs [V, tau_L]."""
    A, B, E = cont_matrices(p)
    Bf = np.hstack([B, E])
    Ad, Bfd, *_ = cont2discrete((A, Bf, np.eye(2), np.zeros((2, 2))), ts, "zoh")
    return Ad, Bfd[:, :1], Bfd[:, 1:]


class Plant:
    def __init__(self, p, ts=TS):
        self.Ad, self.Bd, self.Ed = discretize(p, ts)
        self.x = np.zeros((2, 1))

    def step(self, v, tau):
        self.x = self.Ad @ self.x + self.Bd * v + self.Ed * tau
        return self.x.copy()


# ---------------------------------------------------------------- PID
class PID:
    """PID with derivative-on-measurement, filtered derivative, clamping anti-windup."""
    def __init__(self, kp, ki, kd, tf=0.005, ts=TS):
        self.kp, self.ki, self.kd, self.ts = kp, ki, kd, ts
        self.a = tf / (tf + ts)
        self.reset()

    def reset(self):
        self.integ = 0.0
        self.y_prev = 0.0
        self.dy = 0.0

    def __call__(self, r, y, i_meas=None):
        e = r - y
        self.dy = self.a * self.dy + (1 - self.a) * (y - self.y_prev) / self.ts
        self.y_prev = y
        u_unsat = self.kp * e + self.integ - self.kd * self.dy
        u = float(np.clip(u_unsat, -VMAX, VMAX))
        saturated = u != u_unsat
        # Clamping anti-windup: stop integrating while the output is saturated AND the error
        # would push the command further into saturation.
        if not (saturated and np.sign(e) == np.sign(u_unsat)):
            self.integ += self.ki * self.ts * e
        return u


# ------------------------------------------------- LQR with integral action
def design_lqr_integral(p, q_i, q_w, q_z, r_u, ts=TS):
    Ad, Bd, _ = discretize(p, ts)
    C = np.array([[0.0, 1.0]])
    Aa = np.block([[Ad, np.zeros((2, 1))], [-ts * C, np.ones((1, 1))]])
    Ba = np.vstack([Bd, [[0.0]]])
    Q = np.diag([q_i, q_w, q_z])
    P = solve_discrete_are(Aa, Ba, Q, np.array([[r_u]]))
    K = np.linalg.solve(np.array([[r_u]]) + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
    return K, Aa, Ba


class LQRI:
    """Full-state feedback (measured i and w) + integral of speed error."""
    def __init__(self, K, ts=TS):
        self.K, self.ts = K, ts
        self.reset()

    def reset(self):
        self.z = 0.0

    def __call__(self, r, y, i_meas):
        x = np.array([[i_meas], [y], [self.z]])
        u_unsat = -float((self.K @ x).item())
        u = float(np.clip(u_unsat, -VMAX, VMAX))
        saturated = u != u_unsat
        e = r - y
        if not (saturated and np.sign(e) == np.sign(u_unsat)):   # clamping anti-windup
            self.z += self.ts * e
        return u


# ---------------------------------------------------- LQG (speed only)
def design_kalman(p, q_i, q_w, q_tau, r_meas, ts=TS):
    """Steady-state Kalman filter for x=[i, w, tau_L] (tau_L as random walk), y = w."""
    Ad, Bd, Ed = discretize(p, ts)
    Ae = np.block([[Ad, Ed], [np.zeros((1, 2)), np.ones((1, 1))]])
    Be = np.vstack([Bd, [[0.0]]])
    Ce = np.array([[0.0, 1.0, 0.0]])
    Qn = np.diag([q_i, q_w, q_tau])
    P = solve_discrete_are(Ae.T, Ce.T, Qn, np.array([[r_meas]]))
    S = Ce @ P @ Ce.T + r_meas
    Lk = P @ Ce.T @ np.linalg.inv(S)
    return Ae, Be, Ce, Lk


class LQG:
    """Kalman filter (speed measurement only) feeding the LQR-integral gains."""
    def __init__(self, K, Ae, Be, Ce, Lk, ts=TS):
        self.K, self.Ae, self.Be, self.Ce, self.Lk, self.ts = K, Ae, Be, Ce, Lk, ts
        self.reset()

    def reset(self):
        self.z = 0.0
        self.xh = np.zeros((3, 1))
        self.u_prev = 0.0

    def __call__(self, r, y, i_meas=None):
        # predict with the last applied input, then correct with the new measurement
        xp = self.Ae @ self.xh + self.Be * self.u_prev
        self.xh = xp + self.Lk @ (np.array([[y]]) - self.Ce @ xp)
        x = np.array([[self.xh[0, 0]], [self.xh[1, 0]], [self.z]])
        u_unsat = -float((self.K @ x).item())
        u = float(np.clip(u_unsat, -VMAX, VMAX))
        saturated = u != u_unsat
        e = r - y
        if not (saturated and np.sign(e) == np.sign(u_unsat)):   # clamping anti-windup
            self.z += self.ts * e
        self.u_prev = u
        return u
