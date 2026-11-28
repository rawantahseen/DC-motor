"""Run every experiment; write figures/*.png and results.json.   Usage: python run_all.py"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, least_squares
from scipy.signal import cont2discrete
from motor import (NOMINAL, TS, VMAX, LQG, LQRI, PID, Plant, cont_matrices,
                   design_kalman, design_lqr_integral)
from sim import (SIG_I, SIG_W, T_LOAD, TAU_LOAD, metrics, run)

OUT = "figures"                      # figures go here; results.json is written next to this script
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "font.size": 9})
COL = {"PID": "#d95f02", "LQR+I": "#1b9e77", "LQG": "#7570b3"}

# ------------------------------------------------------------------ 1. tuning
def pid_cost(logp):
    kp, ki, kd = np.exp(logp)
    m = metrics(run(PID(kp, ki, kd), noise=False))
    pen = 20 * m["overshoot_pct"] + (0 if np.isfinite(m["settle_ms"]) else 1e3)
    return m["IAE"] + 0.01 * (m["settle_ms"] if np.isfinite(m["settle_ms"]) else 1e3) + 0.05 * pen

res = minimize(pid_cost, np.log([0.3, 6, 5e-4]), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=200))
KP, KI, KD = np.exp(res.x)
Q_LQR = dict(q_i=1.0, q_w=0.5, q_z=2e4, r_u=1.0)
K_LQR, Aa, Ba = design_lqr_integral(NOMINAL, **Q_LQR)
KAL = dict(q_i=1e-3, q_w=1e-2, q_tau=1e-4, r_meas=SIG_W ** 2)
Ae, Be, Ce, Lk = design_kalman(NOMINAL, **KAL)

def make(name):
    if name == "PID":   return PID(KP, KI, KD)
    if name == "LQR+I": return LQRI(K_LQR)
    return LQG(K_LQR, Ae, Be, Ce, Lk)

results = {"gains": {"PID": dict(Kp=KP, Ki=KI, Kd=KD, Tf_s=0.005),
                     "LQR_K": K_LQR.ravel().tolist(), "LQR_weights": Q_LQR,
                     "Kalman_L": Lk.ravel().tolist(), "Kalman_noise": KAL},
           "motor": NOMINAL, "Ts_s": TS, "Vmax": VMAX}

# ------------------------------------------------- 1b. model sanity check
pl = Plant(NOMINAL)
for _ in range(int(2.0 / TS)):
    xs = pl.step(6.0, 0.0)
results["sanity_check"] = dict(
    sim_speed_at_6V=float(xs[1, 0]),
    analytic_speed_at_6V=float(6.0 * NOMINAL["Kt"] / (NOMINAL["b"] * NOMINAL["R"] + NOMINAL["Kt"] * NOMINAL["Ke"])))

# ------------------------------------------------- 2. open-loop motor analysis
A, B, E = cont_matrices(NOMINAL)
poles = np.linalg.eigvals(A)
results["open_loop_poles"] = [complex(p).real for p in poles]
results["dc_gain_rad_s_per_V"] = float(NOMINAL["Kt"] / (NOMINAL["b"] * NOMINAL["R"] + NOMINAL["Kt"] * NOMINAL["Ke"]))
results["time_constants_ms"] = [float(-1e3 / p.real) for p in poles]

# PID loop margins (continuous-time approximation)
def margins():
    num_g = [NOMINAL["Kt"]]
    den_g = [NOMINAL["J"] * NOMINAL["L"], NOMINAL["J"] * NOMINAL["R"] + NOMINAL["b"] * NOMINAL["L"],
             NOMINAL["b"] * NOMINAL["R"] + NOMINAL["Kt"] * NOMINAL["Ke"]]
    w = np.logspace(0, 4, 4000)
    s = 1j * w
    G = np.polyval(num_g, s) / np.polyval(den_g, s)
    Cc = KP + KI / s + KD * s / (0.005 * s + 1)
    Lw = G * Cc
    mag, ph = np.abs(Lw), np.unwrap(np.angle(Lw))
    i_gc = np.where(mag <= 1)[0][0]
    pm = 180 + np.degrees(ph[i_gc])
    idx = np.where(ph <= -np.pi)[0]
    gm = 20 * np.log10(1 / mag[idx[0]]) if len(idx) else np.inf
    return w, mag, np.degrees(ph), w[i_gc], pm, gm
wf, mag, ph, wgc, pm, gm = margins()
results["PID_margins"] = dict(crossover_rad_s=float(wgc), phase_margin_deg=float(pm), gain_margin_dB=float(gm))

# ------------------------------------------ 3. nominal comparison, with noise
runs = {n: run(make(n), noise=True, seed=1) for n in COL}
results["nominal"] = {n: {k: float(v) for k, v in metrics(o).items()} for n, o in runs.items()}

fig, ax = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
for n, o in runs.items():
    ax[0].plot(o["t"], o["w"], color=COL[n], label=n, lw=1.4)
    ax[1].plot(o["t"], o["v"], color=COL[n], lw=1)
    ax[2].plot(o["t"], o["i"], color=COL[n], lw=1)
ax[0].plot(o["t"], o["r"], "k--", lw=1, label="reference")
ax[0].axvline(T_LOAD, color="gray", ls=":"); ax[1].axvline(T_LOAD, color="gray", ls=":")
ax[0].set_ylabel("speed (rad/s)"); ax[1].set_ylabel("voltage (V)"); ax[2].set_ylabel("current (A)"); ax[2].set_xlabel("time (s)")
ax[0].legend(ncol=4, loc="lower right"); ax[1].axhline(VMAX, color="r", lw=.6); ax[1].axhline(-VMAX, color="r", lw=.6)
ax[0].set_title("Speed step 0→100 rad/s, then 0.10 N·m load step at t = 0.7 s (noisy sensors, ±12 V limit)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_nominal_comparison.png"); plt.close(fig)

# zoom on load disturbance
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for n, o in runs.items():
    m = (o["t"] > 0.68) & (o["t"] < 0.85)
    ax[0].plot(o["t"][m], o["w"][m], color=COL[n], label=n)
    m2 = (o["t"] > 0.04) & (o["t"] < 0.2)
    ax[1].plot(o["t"][m2], o["w"][m2], color=COL[n])
ax[0].set_title("Load-disturbance rejection"); ax[1].set_title("Step-response detail")
for a in ax: a.set_xlabel("time (s)"); a.set_ylabel("speed (rad/s)")
ax[0].legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_disturbance_and_step_zoom.png"); plt.close(fig)

# Kalman filter: estimated vs true current and load torque
o = runs["LQG"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
ax[0].plot(o["t"], o["tau_hat"], color=COL["LQG"], label="estimated τ_L")
ax[0].plot(o["t"], np.where(o["t"] >= T_LOAD, TAU_LOAD, 0.0), "k--", label="true τ_L")
ax[0].set_title("Kalman estimate of load torque (N·m)"); ax[0].set_xlabel("time (s)"); ax[0].legend()
ax[1].plot(o["t"], o["wm"], color="lightgray", lw=.6, label="noisy speed measurement")
ax[1].plot(o["t"], o["w"], color=COL["LQG"], label="true speed"); ax[1].set_xlim(0.25, 0.4); ax[1].set_ylim(98, 102)
ax[1].set_title("Noisy measurement vs true speed"); ax[1].set_xlabel("time (s)"); ax[1].legend()
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_kalman_estimates.png"); plt.close(fig)

# Bode of PID loop
fig, ax = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
ax[0].semilogx(wf, 20 * np.log10(mag), color=COL["PID"]); ax[0].axhline(0, color="k", lw=.6)
ax[1].semilogx(wf, ph, color=COL["PID"]); ax[1].axhline(-180, color="k", lw=.6)
ax[0].set_ylabel("magnitude (dB)"); ax[1].set_ylabel("phase (deg)"); ax[1].set_xlabel("rad/s")
ax[0].set_title(f"PID loop: crossover {wgc:.0f} rad/s, phase margin {pm:.0f}°")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_pid_bode.png"); plt.close(fig)

# ---------------------------------------- 4. robustness: Monte-Carlo ±30 % params
rng = np.random.default_rng(42)
N_MC = 60
mc = {n: [] for n in COL}
for k in range(N_MC):
    p = {key: val * rng.uniform(0.7, 1.3) for key, val in NOMINAL.items()}
    p["Ke"] = p["Kt"]                       # keep Kt = Ke (SI units)
    for n in COL:
        m = metrics(run(make(n), p=p, noise=True, seed=100 + k))
        mc[n].append(m)
summ = {}
for n in COL:
    arr = {key: np.array([m[key] for m in mc[n]]) for key in mc[n][0]}
    ok = (arr["overshoot_pct"] < 5) & np.isfinite(arr["settle_ms"]) & (arr["settle_ms"] < 200) & (arr["sse"] < 1.0)
    summ[n] = dict(pass_rate_pct=float(100 * ok.mean()),
                   overshoot_mean=float(arr["overshoot_pct"].mean()), overshoot_max=float(arr["overshoot_pct"].max()),
                   settle_mean_ms=float(np.nanmean(arr["settle_ms"])), settle_max_ms=float(np.nanmax(arr["settle_ms"])),
                   IAE_mean=float(arr["IAE"].mean()), IAE_std=float(arr["IAE"].std()),
                   load_dip_mean=float(arr["load_dip"].mean()), load_dip_max=float(arr["load_dip"].max()))
results["monte_carlo"] = dict(runs=N_MC, spread="uniform ±30% on R, L, Kt(=Ke), J, b", summary=summ)
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.2))
for a, key, lab in zip(ax, ["IAE", "overshoot_pct", "load_dip"], ["IAE (rad)", "overshoot (%)", "load-step speed dip (rad/s)"]):
    a.boxplot([[m[key] for m in mc[n]] for n in COL], tick_labels=list(COL))
    a.set_title(lab)
fig.suptitle(f"Robustness: {N_MC} random motors, parameters ±30 %, controllers NOT retuned", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_robustness_montecarlo.png", bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------ 4b. anti-windup demonstration
class PIDNoAW(PID):
    """Same PID but the integrator keeps accumulating while the voltage is saturated."""
    def __call__(self, r, y, i_meas=None):
        e = r - y
        self.dy = self.a * self.dy + (1 - self.a) * (y - self.y_prev) / self.ts
        self.y_prev = y
        u = float(np.clip(self.kp * e + self.integ - self.kd * self.dy, -VMAX, VMAX))
        self.integ += self.ki * self.ts * e
        return u
o_aw, o_no = run(PID(KP, KI, KD), noise=False), run(PIDNoAW(KP, KI, KD), noise=False)
results["anti_windup"] = dict(with_clamping=dict(overshoot_pct=metrics(o_aw)["overshoot_pct"], settle_ms=metrics(o_aw)["settle_ms"]),
                              without=dict(overshoot_pct=metrics(o_no)["overshoot_pct"], settle_ms=metrics(o_no)["settle_ms"]))
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
ax[0].plot(o_no["t"], o_no["w"], color="firebrick", label="no anti-windup"); ax[0].plot(o_aw["t"], o_aw["w"], color=COL["PID"], label="with clamping")
ax[0].plot(o_aw["t"], o_aw["r"], "k--", lw=.8); ax[0].set_xlim(0, 0.4); ax[0].set_title("Speed (rad/s)"); ax[0].legend(); ax[0].set_xlabel("time (s)")
ax[1].plot(o_no["t"], o_no["v"], color="firebrick"); ax[1].plot(o_aw["t"], o_aw["v"], color=COL["PID"]); ax[1].set_xlim(0, 0.4)
ax[1].set_title("Voltage command (V)"); ax[1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_anti_windup.png"); plt.close(fig)

# --------------------------- 5. system identification from noisy (synthetic) data
TRUE = dict(NOMINAL)
TRUE.update(J=2.6e-4, b=1.6e-4, Kt=0.047, Ke=0.047)       # "unknown" real motor
rng = np.random.default_rng(7)
V_TEST = 6.0
n_id = int(0.4 / TS)
plant = Plant(TRUE)
w_data, i_data = np.zeros(n_id), np.zeros(n_id)
for k in range(n_id):
    x = plant.step(V_TEST, 0.0)
    w_data[k] = x[1, 0] + rng.normal(0, SIG_W)
    i_data[k] = x[0, 0] + rng.normal(0, SIG_I)

def simulate(theta):
    J, b, K = np.exp(theta)
    p = dict(NOMINAL); p.update(J=J, b=b, Kt=K, Ke=K)       # R and L assumed measured
    pl = Plant(p); wv, iv = np.zeros(n_id), np.zeros(n_id)
    for k in range(n_id):
        x = pl.step(V_TEST, 0.0); wv[k], iv[k] = x[1, 0], x[0, 0]
    return wv, iv

def resid(theta):
    wv, iv = simulate(theta)
    return np.concatenate([(wv - w_data) / SIG_W, (iv - i_data) / SIG_I])

th0 = np.log([1e-4, 1e-3, 0.03])
fit = least_squares(resid, th0, x_scale=1.0)
J_h, b_h, K_h = np.exp(fit.x)
Jac = fit.jac
cov = np.linalg.inv(Jac.T @ Jac)
sd_rel = np.sqrt(np.diag(cov))                              # relative std (log-parameters)
results["identification"] = dict(
    true=dict(J=TRUE["J"], b=TRUE["b"], K=TRUE["Kt"]),
    estimated=dict(J=float(J_h), b=float(b_h), K=float(K_h)),
    rel_std_pct=dict(J=float(sd_rel[0] * 100), b=float(sd_rel[1] * 100), K=float(sd_rel[2] * 100)),
    error_pct=dict(J=float((J_h / TRUE["J"] - 1) * 100), b=float((b_h / TRUE["b"] - 1) * 100), K=float((K_h / TRUE["Kt"] - 1) * 100)),
    note="Synthetic data: 6 V open-loop step on a simulated motor with noise; R and L taken as known.")
wv, iv = simulate(fit.x)
tt = np.arange(n_id) * TS
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
ax[0].plot(tt, w_data, color="lightgray", lw=.7, label="noisy data"); ax[0].plot(tt, wv, color=COL["LQR+I"], label="fitted model")
ax[0].set_title("Speed (rad/s)"); ax[0].legend(); ax[0].set_xlabel("time (s)")
ax[1].plot(tt, i_data, color="lightgray", lw=.7); ax[1].plot(tt, iv, color=COL["LQR+I"]); ax[1].set_title("Current (A)"); ax[1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_identification.png"); plt.close(fig)

# design with identified model, apply to the "true" motor, compare to nominal-model design
p_id = dict(NOMINAL); p_id.update(J=J_h, b=b_h, Kt=K_h, Ke=K_h)
K_id, *_ = design_lqr_integral(p_id, **Q_LQR)
m_nom = metrics(run(LQRI(K_LQR), p=TRUE, noise=True, seed=3))
m_id = metrics(run(LQRI(K_id), p=TRUE, noise=True, seed=3))
results["identification"]["lqr_on_true_motor"] = dict(
    designed_with_nominal_model={k: float(v) for k, v in m_nom.items()},
    designed_with_identified_model={k: float(v) for k, v in m_id.items()})

with open("results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)
print(json.dumps(results, indent=2, default=float))
