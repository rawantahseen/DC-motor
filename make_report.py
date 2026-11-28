import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

r = json.load(open("results.json"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=3)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.2, leading=12.3)
S = ParagraphStyle("s", parent=B, fontSize=8, textColor=colors.HexColor("#555555"))
def P(t, st=B): return Paragraph(t, st)
def fig(name, w=15.5):
    from PIL import Image as PI
    name = "figures/" + name
    iw, ih = PI.open(name).size
    return Image(name, width=w * cm, height=w * cm * ih / iw)

m, g, nom, mc = r["motor"], r["gains"], r["nominal"], r["monte_carlo"]["summary"]
idn, aw, mg = r["identification"], r["anti_windup"], r["PID_margins"]
def tbl(data, widths):
    t = Table(data, colWidths=[w * cm for w in widths])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.3), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                           ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t

doc = SimpleDocTemplate("DC_motor_control_report.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                        title="DC motor speed control: PID, LQR and LQG", author="Rawan Tahseen")
el = []
el += [P("Speed Control of a DC Motor: PID, LQR with Integral Action and LQG", H1),
       P("Python simulation study (numpy / scipy). All results come from <i>run_all.py</i>; every number below is read from <i>results.json</i>. "
         "This is a simulation study: there is no hardware and no Simulink model.", S), Spacer(1, 6)]

el += [P("1. Model", H2),
       P(f"Armature-controlled permanent-magnet DC motor, states <i>i</i> (A) and <i>&omega;</i> (rad/s), input voltage <i>V</i>, load torque <i>&tau;<sub>L</sub></i>: "
         f"L di/dt = V &minus; R i &minus; K<sub>e</sub> &omega;;&nbsp; J d&omega;/dt = K<sub>t</sub> i &minus; b &omega; &minus; &tau;<sub>L</sub>. "
         f"Parameters (a small 12 V motor, chosen as plausible values, not taken from a datasheet): R = {m['R']} &Omega;, L = {m['L']*1e3:.0f} mH, "
         f"K<sub>t</sub> = K<sub>e</sub> = {m['Kt']} N&middot;m/A, J = {m['J']:.0e} kg&middot;m&sup2;, b = {m['b']:.0e} N&middot;m&middot;s. "
         f"Open-loop time constants are {r['time_constants_ms'][0]:.1f} ms (electrical) and {r['time_constants_ms'][1]:.0f} ms (mechanical); "
         f"DC gain {r['dc_gain_rad_s_per_V']:.1f} rad/s per volt. The plant is discretised exactly (zero-order hold, T<sub>s</sub> = {r['Ts_s']*1e3:.1f} ms). "
         f"Check: the simulated speed at 6 V ({r['sanity_check']['sim_speed_at_6V']:.4f} rad/s) equals the analytic value ({r['sanity_check']['analytic_speed_at_6V']:.4f} rad/s)."),
       P("Realism features: &plusmn;12 V voltage limit, speed-sensor noise (0.3 rad/s) and current-sensor noise (0.01 A), a 0.10 N&middot;m load-torque step at t = 0.7 s.")]

el += [P("2. Controllers", H2),
       P(f"<b>PID</b> (speed error &rarr; voltage): derivative on measurement with a 5 ms filter and clamping anti-windup. Gains found by Nelder&ndash;Mead on a cost of IAE, settling time and overshoot "
         f"(K<sub>p</sub> = {g['PID']['Kp']:.2f}, K<sub>i</sub> = {g['PID']['Ki']:.0f}, K<sub>d</sub> = {g['PID']['Kd']:.1e}). The optimiser drove K<sub>d</sub> to almost zero, so this is effectively a PI controller. "
         f"Linear loop analysis: crossover {mg['crossover_rad_s']:.0f} rad/s, phase margin {mg['phase_margin_deg']:.0f}&deg;."),
       P(f"<b>LQR with integral action</b>: discrete-time LQR on the state [i, &omega;, &int;(r&minus;&omega;)], weights Q = diag({g['LQR_weights']['q_i']:g}, {g['LQR_weights']['q_w']:g}, {g['LQR_weights']['q_z']:g}), R = 1, "
         f"gain K = [{g['LQR_K'][0]:.2f}, {g['LQR_K'][1]:.2f}, {g['LQR_K'][2]:.1f}]. Uses measured current and speed. Weights were set by hand, not by the optimiser used for the PID."),
       P("<b>LQG</b>: the same LQR gains fed by a steady-state Kalman filter that sees only the noisy speed measurement and estimates [i, &omega;, &tau;<sub>L</sub>] (load torque modelled as a random walk).")]

rows = [["Nominal run (noisy)", "PID", "LQR+I", "LQG"]]
for key, lab, f in [("rise_ms", "rise time 10-90% (ms)", "{:.1f}"), ("overshoot_pct", "overshoot (%)", "{:.2f}"), ("settle_ms", "settling 2% (ms)", "{:.1f}"),
                    ("load_dip", "speed dip at load step (rad/s)", "{:.2f}"), ("IAE", "IAE (rad)", "{:.2f}"), ("v_jitter", "voltage noise, std (V)", "{:.2f}"), ("i_max", "peak current (A)", "{:.1f}")]:
    rows.append([lab] + [f.format(nom[n][key]) for n in ("PID", "LQR+I", "LQG")])
el += [Spacer(1, 4), tbl(rows, [6, 3, 3, 3]), Spacer(1, 4), fig("fig1_nominal_comparison.png", 14)]
el += [P("<b>Reading the results.</b> All three reach 100 rad/s in about 40 ms with almost no overshoot and no steady-state error. The step is limited by the 12 V supply for the first ~50 ms, "
         "so the controllers look alike there. The differences show up elsewhere: the tuned PID rejects the load step better (smaller dip), while LQR and LQG put much less noise on the voltage "
         "command (LQG about a quarter of the PID's), and LQG achieves this from the speed sensor alone and also estimates the load torque. These are comparisons of these particular tunings, not general statements about PID versus LQR.")]

el += [PageBreak(), P("3. Robustness, anti-windup and estimation", H2),
       P(f"<b>Monte-Carlo robustness.</b> {r['monte_carlo']['runs']} random motors with R, L, K<sub>t</sub> (= K<sub>e</sub>), J and b each varied uniformly &plusmn;30%, controllers not retuned. "
         f"Specification: overshoot &lt; 5%, settling &lt; 200 ms, steady-state error &lt; 1 rad/s. Pass rate: PID {mc['PID']['pass_rate_pct']:.0f}%, LQR+I {mc['LQR+I']['pass_rate_pct']:.0f}%, LQG {mc['LQG']['pass_rate_pct']:.0f}%. "
         f"Worst overshoot {mc['PID']['overshoot_max']:.1f}% / {mc['LQR+I']['overshoot_max']:.1f}% / {mc['LQG']['overshoot_max']:.1f}%."),
       fig("fig5_robustness_montecarlo.png", 15.5),
       P(f"<b>Anti-windup.</b> With the 12 V limit the integrator would otherwise keep accumulating during the start-up saturation. Without clamping the PID overshoots by {aw['without']['overshoot_pct']:.0f}% "
         f"(settling {aw['without']['settle_ms']:.0f} ms); with clamping the overshoot is essentially zero (settling {aw['with_clamping']['settle_ms']:.0f} ms)."),
       fig("fig7_anti_windup.png", 14),
       P("<b>Kalman filter.</b> From the noisy speed alone the filter recovers the load-torque step (estimate is noisy but unbiased on average) and supplies the current estimate used by the LQG controller."),
       fig("fig3_kalman_estimates.png", 14)]

el += [P("4. Parameter identification and redesign", H2),
       P(f"A 6 V open-loop step was simulated on a &ldquo;true&rdquo; motor whose J, b and K differ from the nominal values, with measurement noise added. R and L were assumed known. Nonlinear least squares on speed and current "
         f"recovered J = {idn['estimated']['J']:.3e} (true {idn['true']['J']:.3e}), b = {idn['estimated']['b']:.3e} (true {idn['true']['b']:.3e}), K = {idn['estimated']['K']:.4f} (true {idn['true']['K']:.4f}); "
         f"errors {idn['error_pct']['J']:.2f}%, {idn['error_pct']['b']:.2f}%, {idn['error_pct']['K']:.3f}%. "
         f"<b>These errors are optimistic:</b> the data are synthetic and the fitted model has exactly the structure that generated them. Real measurements would add unmodelled friction, nonlinearities and sensor effects."),
       fig("fig6_identification.png", 14),
       P(f"Applying the LQR designed from the identified model to the true motor gave {idn['lqr_on_true_motor']['designed_with_identified_model']['overshoot_pct']:.2f}% overshoot, "
         f"compared with {idn['lqr_on_true_motor']['designed_with_nominal_model']['overshoot_pct']:.2f}% when designed from the (wrong) nominal model.")]

el += [P("5. Scope and next steps", H2),
       P("This is a simulation study: the motor parameters are representative values for a small 12 V motor, not measurements, and the identification step uses simulated data. "
         "Natural next steps are (1) to validate the model and the identification on a real motor, (2) to add a current limit or inner current loop, since the start-up current approaches the 10 A stall value, "
         "(3) to model quantisation, delay and Coulomb friction, which are not included (only Gaussian sensor noise is), and "
         "(4) to tune the PID and LQR with the same procedure and test robustness beyond parameter variation, since the PID was tuned numerically and the LQR weights by hand.")]
doc.build(el)
print("ok")
