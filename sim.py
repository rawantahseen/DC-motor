"""Closed-loop simulation of a controller on the DC motor, and performance metrics.

Scenario: speed reference steps 0 -> W_REF at T_STEP, a load-torque step TAU_LOAD is applied at
T_LOAD, the supply is limited to +/- VMAX and both sensors are noisy.
"""
import numpy as np
from motor import NOMINAL, TS, Plant

T_END = 1.4
T_STEP = 0.05          # reference step time (s)
T_LOAD = 0.7           # load-torque step time (s)
W_REF = 100.0          # rad/s  (~955 rpm)
TAU_LOAD = 0.10        # N*m
SIG_W = 0.3            # speed sensor noise std (rad/s)
SIG_I = 0.01           # current sensor noise std (A)


def run(ctrl, p=NOMINAL, noise=True, seed=0, tau_load=TAU_LOAD, w_ref=W_REF, t_end=T_END):
    """Simulate `ctrl` on a motor with parameters `p`; returns a dict of time series."""
    rng = np.random.default_rng(seed)
    plant = Plant(p)
    ctrl.reset()
    n = int(round(t_end / TS))
    t = np.arange(n) * TS
    out = {k: np.zeros(n) for k in ("w", "i", "v", "r", "wm", "tau_hat")}
    w_meas, i_meas = 0.0, 0.0
    for k in range(n):
        r = w_ref if t[k] >= T_STEP else 0.0
        tau = tau_load if t[k] >= T_LOAD else 0.0
        v = ctrl(r, w_meas, i_meas)
        x = plant.step(v, tau)
        w_meas = x[1, 0] + (rng.normal(0, SIG_W) if noise else 0.0)
        i_meas = x[0, 0] + (rng.normal(0, SIG_I) if noise else 0.0)
        out["w"][k], out["i"][k], out["v"][k], out["r"][k], out["wm"][k] = x[1, 0], x[0, 0], v, r, w_meas
        out["tau_hat"][k] = ctrl.xh[2, 0] if hasattr(ctrl, "xh") else np.nan
    out["t"] = t
    return out


def metrics(o):
    """Step-response and disturbance metrics from a `run` result.

    rise_ms          10-90 % rise time of the speed step
    overshoot_pct    peak above the reference, in percent
    settle_ms        time after the step until speed stays within 2 % of the reference
    load_dip         largest speed drop (rad/s) after the load-torque step
    load_recovery_ms time until speed is back within 2 % after the load step
                     (0 means it never left the 2 % band)
    sse              steady-state speed error (rad/s), mean over the last 0.1 s
    IAE              integral of |reference - speed| (rad)
    v_max, i_max     peak voltage (V) and current (A)
    v_jitter         standard deviation of the voltage command over the last 0.1 s (V),
                     a measure of how much sensor noise reaches the actuator
    """
    t, w = o["t"], o["w"]
    seg = (t >= T_STEP) & (t < T_LOAD)
    ts_, ws = t[seg] - T_STEP, w[seg]
    final = W_REF
    def first(cond):
        idx = np.where(cond)[0]
        return ts_[idx[0]] if len(idx) else np.nan
    t10, t90 = first(ws >= 0.1 * final), first(ws >= 0.9 * final)
    overshoot = max(0.0, (ws.max() - final) / final * 100)
    outside = np.where(np.abs(ws - final) > 0.02 * final)[0]
    settle = ts_[outside[-1] + 1] if len(outside) and outside[-1] + 1 < len(ts_) else (0.0 if not len(outside) else np.nan)
    seg2 = t >= T_LOAD
    t2, w2 = t[seg2] - T_LOAD, w[seg2]
    dip = final - w2.min()
    out2 = np.where(np.abs(w2 - final) > 0.02 * final)[0]
    recov = t2[out2[-1] + 1] if len(out2) and out2[-1] + 1 < len(t2) else (0.0 if not len(out2) else np.nan)
    sse = abs(np.mean(w[t > t[-1] - 0.1]) - final)
    iae = np.sum(np.abs(o["r"] - w)) * TS
    return dict(rise_ms=(t90 - t10) * 1e3, overshoot_pct=overshoot, settle_ms=settle * 1e3,
                load_dip=dip, load_recovery_ms=recov * 1e3, sse=sse, IAE=iae,
                v_max=np.abs(o["v"]).max(), i_max=np.abs(o["i"]).max(),
                v_jitter=float(np.std(o["v"][t > t[-1] - 0.1])))
