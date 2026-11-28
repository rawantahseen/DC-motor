# DC Motor Speed Control: PID, LQR and LQG

A simulation study of speed control for an armature-controlled DC motor. Three controllers are
designed, compared under noise, a voltage limit and a load disturbance, and tested for robustness
to parameter variation. The model parameters are also identified from noisy data.

This is a **simulation-only** project written in Python (NumPy, SciPy, Matplotlib). There is no
hardware and no Simulink model, and the motor parameters are plausible values for a small 12 V
motor, not measurements.

![Nominal comparison](figures/fig1_nominal_comparison.png)

## What it does

| Part | Description |
|---|---|
| Model | Electrical and mechanical equations of the motor, discretised exactly (zero-order hold, Ts = 0.5 ms). Checked against the analytic steady-state gain. |
| PID | Speed-error PID with filtered derivative on measurement and clamping anti-windup. Gains tuned numerically (Nelder-Mead on IAE, settling time and overshoot). The optimiser drove Kd to almost zero, so it behaves as a PI controller. |
| LQR + integral action | Discrete LQR on the state [current, speed, integral of speed error]. Weights chosen by hand. |
| LQG | The same LQR gains fed by a steady-state Kalman filter that sees only the noisy speed and estimates current and load torque. |
| Robustness | 60 random motors with R, L, Kt (= Ke), J and b each varied uniformly by +/-30 %; controllers are not retuned. |
| Anti-windup | PID with and without clamping on the saturated start-up. |
| Identification | Inertia, friction and torque constant fitted by nonlinear least squares to noisy **simulated** step data; the LQR is then redesigned from the identified model. |

Conditions: +/-12 V supply limit, speed noise 0.3 rad/s, current noise 0.01 A, speed step 0 -> 100 rad/s,
0.10 N·m load-torque step at t = 0.7 s.

## Results

Nominal motor, noisy sensors (`results.json`):

| Metric | PID | LQR + I | LQG |
|---|---|---|---|
| Rise time 10-90 % (ms) | 41.0 | 43.5 | 43.0 |
| Overshoot (%) | 0.49 | 0.30 | 0.30 |
| Settling time, 2 % (ms) | 52.0 | 59.5 | 58.5 |
| Speed dip at load step (rad/s) | 1.18 | 1.94 | 2.02 |
| Voltage noise, std (V) | 0.93 | 0.47 | 0.24 |
| Peak current (A) | 9.5 | 9.4 | 9.4 |

- All three controllers track the step with no steady-state error. The first ~50 ms of the step is
  limited by the 12 V supply, so the controllers look alike there.
- The tuned PID rejects the load step best; LQR and LQG put much less noise on the voltage command,
  and LQG does so from the speed sensor alone. These compare these particular tunings, not PID
  versus LQR in general (the PID was tuned by an optimiser, the LQR weights by hand).
- Without anti-windup the PID overshoots by about 63 % after the saturated start-up; with clamping the
  overshoot is essentially zero.
- Robustness: all 60 random motors met the specification (overshoot < 5 %, settling < 200 ms,
  steady-state error < 1 rad/s) for every controller; worst-case overshoot 1.3 % (PID) and 1.9 %
  (LQR+I, LQG).
- Identification: errors of 0.05 % (J), 0.13 % (b) and 0.007 % (K). These are optimistic: the data are
  synthetic and the fitted model has exactly the structure that generated them.

More figures are in `figures/`; the 4-page write-up is `DC_motor_control_report.pdf`.

## Run it

```bash
pip install -r requirements.txt
python run_all.py        # about 1 minute: runs all experiments, writes figures/ and results.json
python make_report.py    # builds DC_motor_control_report.pdf from results.json
```

All random numbers use fixed seeds, so results are reproducible. Developed and tested with Python 3.13,
NumPy 2.5, SciPy 1.18 and Matplotlib 3.11 (Matplotlib 3.9 or newer is required).

## Files

```
motor.py                      motor model, PID, LQR with integral action, Kalman filter / LQG
sim.py                        closed-loop simulation scenario and performance metrics
run_all.py                    tuning, all experiments, figures, results.json
make_report.py                builds the PDF report from results.json
results.json                  all numbers reported above
DC_motor_control_report.pdf   short report
figures/                      plots (fig1 to fig7)
```

## Scope and next steps

This is a simulation study, so the results describe the model rather than a physical motor.

- **Scope:** the motor parameters are representative values for a small 12 V motor, and the
  identification step uses simulated data with known structure.
- **Validate on hardware:** measure a real motor's R, L, Kt, J and b and repeat the identification
  and the control comparison on it.
- **Add a current limit:** the start-up current approaches the 10 A stall value; an inner current
  loop or limiter would be the next design step.
- **Model more effects:** quantisation, delay and Coulomb friction (only Gaussian sensor noise is modelled now).
- **Tune consistently:** the PID was tuned numerically and the LQR weights by hand; tuning both with
  the same procedure, and testing robustness beyond parameter variation, would make the comparison fairer.
