# CCR-09 preregistration — E4-SIM residual odometry

**Sole thesis coordinator:** Prof. dr. Radu Tudor Ionescu

E4-SIM addresses the pre-hardware simulation component of RQ3. It tests whether a learned body-frame velocity residual improves agreement with simulated LiDAR odometry relative to a shared nominal estimator and an interval-fitted linear residual. The protocol is fixed before official dataset generation, fitting, evaluation, or ROS 2 builds.

## R1 — Frames and SE(2) extrinsic

`base_link` is the rear-axle midpoint. REP-103 conventions apply, with positive yaw and positive steering pointing left. Let `T_{BL} = (r, psi_l)` with `r = [x_l, y_l]^T` denote the LiDAR pose in the body frame. For each LiDAR pose `P_L`, recover `P_B = P_L o T_{BL}^{-1}` by applying the following equations once, before calculating any displacement or velocity.

```text
theta_B = wrap(theta_L - psi_l)
p_B = p_L - R(theta_B) r
```

Here `R(theta)` is the planar rotation from body axes to the reference axes. When the upstream reference is already `base_link`, bypass compensation. Reject ambiguous or inconsistent frame declarations. The default from unchanged `lidar.yaml` is `(0.090, 0, 0)` in metres and radians. Analytical fixtures use `(0.120, 0, pi)` and `(0.120, -0.025, 0.37)`. The extrinsic is fixed independently of the learned model.

## R2 — Causal IMU reduction and command alignment

Use a monotonic integer-nanosecond acquisition clock with `t_n = t_0 + n * 20 ms`. Each interval `I_n = (t_{n-1}, t_n]` contains two paired 100 Hz samples from `/imu/data` and `/imu/linear_accel`. Calculate the arithmetic mean of `(a_x, a_y, omega_z)` over the two samples, taking acceleration exclusively from the linear acceleration (LIA) stream. Compute `theta_n = atan2(2(wz + xy), 1 - 2(y^2 + z^2))` from the latest valid normalized quaternion `(w, x, y, z)` acquired at or before `t_n`, and unwrap chronologically. Use the applied command effective at `t_{n-1}` under causal zero-order hold.

Centered averaging, future samples, orientation interpolation, and callback receipt timestamps are excluded. An invalid tick invalidates every 10-tick window containing it. Online estimates use the nominal fallback until 10 consecutive valid ticks are available.

## R3 — Shared nominal estimator and interval loss

Use `h = 0.020 s`, `tau_v = 0.30 s`, and `alpha = -expm1(-h / tau_v)`. The nominal state starts at rest and is shared by all estimators.

```text
v_{nom,n} = v_{nom,n-1} + alpha * (u_{v,n} - v_{nom,n-1})
v_n^0 = (v_{nom,n}, 0)^T
v^N = v^0
v^R = v^0 + f_R(z_n)
v^M = v^0 + f_M(z_n)
```

For successive scheduled valid scans at `s_k` and `s_{k+1}`, let `D_k = s_{k+1} - s_k`. Superscripts `L` and `I` denote the compensated LiDAR reference and IMU orientation, respectively. `theta_k^I` is the causal IMU yaw at the aligned scan start. For the contributing ticks `s_k < t_n <= s_{k+1}`, use

```text
d_k = R(theta_{B,k}^L)^T (p_{B,k+1}^L - p_{B,k}^L)
A_{kn} = R(theta_n^I - theta_k^I)
d_hat_k = sum_n h * A_{kn} * v_hat_n
l_k = ||d_hat_k - d_k||_2^2 / D_k^2
```

The fitting objective uses the arithmetic mean over accepted interval losses, with the Ridge penalty specified in R4. No interpolated pointwise velocity labels are used.

## R4 — Exact regularized Ridge under the shared interval operator

For each calibration size `K`, calculate the population mean `mu_j` and population standard deviation `sigma_j` exclusively from unique valid calibration windows in accepted fitting intervals. Use `z_{nj} = (x_{nj} - mu_j) / max(sigma_j, 1e-6)` for both learned estimators. Form `q_n = [z_n; 1]` in `R^{51}` and `f_R(z_n) = W q_n`, where `W` is in `R^{2x51}` and `beta = vec(W)` is in `R^{102}` using column-major order.

```text
b_k = (d_k - sum_n h * A_{kn} * v_n^0) / D_k
X_k = (1/D_k) sum_n h * (q_n^T otimes A_{kn}) in R^{2x102}
```

Stack the design blocks and targets into `X` in `R^{2M x 102}` and `b` in `R^{2M}`, where `M` is the count of accepted fitting intervals. The penalty matrix `P = diag(1,...,1,0,0)` has 100 ones and two zeros, leaving the two intercepts unpenalized. Minimize `(1/M)||X beta - b||_2^2 + lambda * beta^T P beta`. Solve `(X^T X + M lambda P) beta_hat = X^T b` in float64 without explicit matrix inversion. Use an augmented SVD solve for rank deficiency. Select `lambda` from `{1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1}` by validation interval RMSE, choosing the larger value on a tie.

## R5 — Non-circular RK4 VEH-1+ plant

The isolated E4-SIM plant uses `L = 0.180 m`, `g = 9.81 m/s^2`, and a 1 ms fourth-order Runge–Kutta step. Use 50 Hz piecewise-constant commands, 100 Hz IMU measurements, 10 Hz LiDAR poses, and rest initialization. Generate reference motion from the plant equations independently of the nominal and learned estimators.

```text
v_x_dot = (k_v u_v - v_x)/tau_v^* - c_d v_x |v_x| - a_r tanh(v_x/0.03)
delta_dot = (g_delta u_delta + b_delta - delta)/tau_delta
r_0 = v_x tan(delta)/L
a_0 = v_x r_0
a_y^* = mu g tanh(a_0/(mu g))
r^* = a_y^*/v_x if v_x > 1e-6, otherwise 0
beta_r^* = -arctan(a_y^*/(mu C_r))
r_dot = (r^* - r)/tau_r
beta_r_dot = (beta_r^* - beta_r)/tau_beta
v_y = v_x tan(beta_r)
p_B_dot = R(theta)(v_x, v_y)^T
theta_dot = r
```

Clamp negative longitudinal speed to zero. Draw parameters uniformly per trajectory from the corresponding in-distribution (ID) or out-of-distribution (OOD) domain.

| Parameter | Unit | ID | OOD |
| --- | --- | --- | --- |
| `k_v` | dimensionless | 0.90–1.08 | 0.72–0.84 |
| `tau_v^*` | s | 0.24–0.38 | 0.40–0.55 |
| `c_d` | m^-1 | 0.04–0.16 | 0.16–0.28 |
| `a_r` | m/s^2 | 0.005–0.025 | 0.025–0.045 |
| `g_delta` | dimensionless | 0.35–0.45 | 0.35–0.45 |
| `b_delta` | rad | -0.012–0.012 | -0.012–0.012 |
| `tau_delta` | s | 0.04–0.10 | 0.04–0.10 |
| `mu` | dimensionless | 0.65–0.95 | 0.20–0.35 |
| `C_r` | m/s^2 | 8–16 | 8–16 |
| `tau_r` | s | 0.03–0.08 | 0.03–0.08 |
| `tau_beta` | s | 0.06–0.15 | 0.06–0.15 |

Include a noise-free matched-`VEH-1` control. Disclose the realized lateral-excitation distributions for the simulated domains.

## R6 — Sensors and reference rejection

The body-frame IMU acceleration is `a_x = v_x_dot - r v_y` and `a_y = v_y_dot + r v_x`. For the nonzero IMU lever-arm fixture `r_I`, add `r_dot J r_I - r^2 r_I`, where `J` is the positive 90-degree planar rotation. The primary simulated IMU is aligned at the rear-axle midpoint.

| 100 Hz observation | White noise SD | Persistent bias SD |
| --- | --- | --- |
| `a_x`, `a_y` | 0.040 m/s^2 | 0.015 m/s^2 |
| `omega_z` | 0.008 rad/s | 0.003 rad/s |
| yaw | 0.003 rad | 0.050 rad |

Yaw also has random-walk increments with SD `0.001 * sqrt(dt)` rad, with `dt` in seconds. Encode yaw in normalized planar quaternions. The 10 Hz LiDAR pose noise has SD 0.0015 m per axis and 0.002 rad in yaw. Scan dropout probability is 0.02 and degraded alignment probability is 0.03. A normal scan has score `U[0.75, 1]`. A degraded scan has score `U[0.20, 0.69]` and ten times the normal pose noise SD.

Accept a scheduled consecutive interval exactly when both scans exist, both scores are at least 0.70, and the required timestamps, orientations, and windows are valid. Never bridge missing scans. Retain the noise-free state exclusively for secondary diagnostics.

## R7 — Whole-trajectory splits and nested calibration

Use 90 trajectories with 1 s of warm-up and 60 s of scored motion each. Each scored trajectory has 600 scheduled LiDAR intervals.

| Split | Trajectories | Inclusive seeds |
| --- | ---: | --- |
| Calibration | 20 | `20000000–20000019` |
| Validation | 10 | `21000000–21000009` |
| ID test | 30 | `22000000–22000029` |
| OOD test | 30 | `23000000–23000029` |

Use NumPy PCG64 with independent child streams for commands, parameters, IMU, and LiDAR. Define `C_5 subset C_10 subset C_20` using the first 5, 10, and 20 calibration seeds in ascending order. `Nominal` corresponds to `K = 0`.

Randomize the order of six 10 s maneuver blocks per trajectory. Include rest and restart, acceleration and braking, steady straight motion, left turn, right turn, and alternating steering with speed change. Each block contains a constant-command plateau of at least 3 s. Use `u_v in {0, 0.15, 0.30, 0.45, 0.50}` m/s and `|u_delta| in {0, 0.10, 0.20, 0.32}` rad, with both steering signs.

## R8 — Metrics, classification and selection

A tick is steady-state exactly when the preceding 1.00 s window of 50 applied-command samples, including the current sample, satisfies `max(u_v) - min(u_v) <= 0.01 m/s` and `max(u_delta) - min(u_delta) <= 0.01 rad`. An interval is steady-state exactly when all contributing ticks are steady-state. Report stationary motion separately.

For trajectory `i`, report `E_i = sqrt((1/M_i) sum_{k in i} l_k)` over its `M_i` accepted intervals. Weight trajectories equally when averaging `E_i` within a split. Use six non-overlapping 10 s drift windows with starts at scored times 0, 10, 20, 30, 40, and 50 s. Each has 500 ticks and requires valid endpoints. Integrate without resetting at intermediate dropouts. Report drift mean, median, 95th percentile, count, and the separate latent-state diagnostic.

The sole confirmatory contrast is MLP versus Ridge on the ID test set at `K = 20`. Average MLP seeds 0–4 within each trajectory before calculating paired differences. Use a paired trajectory percentile bootstrap with 10,000 resamples, seed `24000000`, and a two-sided 95% confidence interval. Secondary results are descriptive.

Before opening the test sets, provisionally select MLP over Ridge only if MLP reduces validation RMSE by at least 5% relative to Ridge. Otherwise select Ridge, with Nominal selected if neither learned estimator improves on Nominal. Confirmatory MLP superiority in simulation requires both a reduction of at least 5% in ID test RMSE relative to Ridge and a strictly negative upper 95% confidence bound for `MLP - Ridge`.

## R9 — ResidualOdomNet and ONNX export

Use `H = 10` samples in oldest-to-newest order. Each sample consists of `[u_v, u_delta, a_x, a_y, omega_z]` in SI units. Flatten in time-major order to 50 dimensions. `ResidualOdomNet` has widths `50 -> 64 -> 32 -> 2`, with ReLU after the first two layers and an unconstrained linear velocity residual in m/s. Exclude batch normalization, dropout, hidden state, and absolute heading. The model has exactly **5,410** trainable parameters (`3,264 + 2,080 + 66`).

Use deterministic CPU AdamW with `lr = 1e-3` and `wd = 1e-4`. Each batch contains 64 complete accepted intervals. Use deterministic shuffled cycles, record their digest, and perform exactly 4,000 updates per run. Train seeds 0–4 at each of the three calibration sizes for 15 runs and 60,000 updates total.

Export all 15 final models as self-contained opset-17 ONNX files, with no external data, embedded standardization, input `odom_window` of type `float32[batch,50]`, and output `delta_v` of type `float32[batch,2]`. Require parity error `<= 1e-5` on at least 1,000 windows and on edge cases. The predetermined integration fixture is seed 0 at `K = 20`.

## R10 — ROS 2 odom_estimator integration

Confine downstream ROS 2 changes to `workspace/src/odom_estimator/**`. Support modes `nominal`, `ridge`, and `mlp`, with `nominal` as the default. Use the exact lag factor `-expm1(-dt/tau_v)`.

| Topic | Rate | QoS |
| --- | --- | --- |
| `/imu/data` | 100 Hz | `sensor_data` |
| `/imu/linear_accel` | 100 Hz | `sensor_data` |
| `/talos/cmd_applied` | 50 Hz | reliable |
| `/talos/odom_est` | 50 Hz | reliable |

Publish odometry for `odom` to `base_link` and integrate both `v_x` and `v_y` into pose. Require a single authoritative publisher in the live end-to-end check. Fail explicitly at startup on invalid mode, schema, dimensions, normalization, missing files, or nonfinite weights. During warm-up or invalid data, fall back to nominal with an observable reason and counter. Reuse ONNX Runtime discovery and linking from `policy_node/CMakeLists.txt`.

All 50 historical tests, the new tests, and unchanged `smoke.sh` must pass with zero errors, failures, or skips. For each mode, perform 500 warm-up ticks followed by 10,000 timed ticks. Require `p99 < 1 ms` and zero deadline misses greater than 20 ms. Report whether the strict maximum is below 1 ms.

## R11 — Semester 2 rosbag2 readiness

Use a shared, versioned schema recording acquisition and receipt timestamps, clock domain, applied commands, paired IMU samples, sequence and loss flags, discontinuities, LiDAR scan identity, pose, frame and quality, `/tf_static`, split, session, battery and surface identifiers, and SHA-256 digests.

For asynchronous reference times, consider every tick interval that overlaps the reference interval. Replace `h` in all estimators and in the Ridge design with

```text
w_{kn} = max(0, min(t_n, s_{k+1}) - max(t_{n-1}, s_k))
```

The positive weights reduce exactly to `h` on aligned timestamps. Require strictly less than 1% packet loss under the `IMU-2` gate, a synthetic bag round-trip, and irregular-timestamp fixtures.

## R12 — Isolation and provenance

Register on `c3/e4-odom-sim` from `51fe8cd317a82378e2231c397764948dd1a10819`. Commit A contains only this preregistration. Commit B contains only the DoD runner and registry. Commit C appends only the `CCR09-01` PASS receipt after both DoD commands succeed on clean Commit B. Preserve the 47-ticket registry prefix byte for byte while extending the registry to 52 unique tickets.

Protect `main` at `bce011eb9813d4fed7ab7e28600d8fcd067e3c76`, `c3/ccr08-d3` at `5228e716f06c9bd7ae095872200ad66f410e98de`, `c3/ros2-d3-topo` at the registration base, and the CCR-08 merge base with `main` at `d552f4a264a5ad46e5ad5f82eed712d02882a61a`. Retain both public tags `milestone-2026-12-05` and `s1-main-2026-12-03` and keep the retired `ubc-2026-12-15` tag absent. Preserve the prior scientific SHA-256 locks, the four protected YAML files `sim.yaml`, `robot.yaml`, `lidar.yaml`, and `intersection.yaml`, `iclp/**`, `sa_labs/**`, `workspace/src/**`, `thesis/sim2d/**`, `thesis/configs/**`, historical datasets, results and preregistrations, and the gitignored thesis status and architecture notes during registration.

Keep `thesis/ml/odom/`, `thesis/runs/e4_odom_sim/`, and `thesis/results/e4_odom_sim/` absent through Commit C. Official work records the execution commit and digests for source inputs, data, splits, normalization, training schedules, and exported artifacts. Adopt amendments only prospectively. Negative and inconclusive outcomes are valid.

### Acceptance gates

- **G0 — Governance**. Freeze the preregistration, preserve the locked refs and files, verify the registry and command syntax, and record the clean registration receipt before official work.
- **G1 — Mathematical correctness**. Pass analytical frame and extrinsic fixtures, the nominal lag and interval operator checks, and exact regularized Ridge checks including the unpenalized intercepts.
- **G2 — Temporal causality**. Verify integer clock alignment, exact pairing and reduction, causal yaw and command availability, and propagation of invalidity through the 10-tick window and nominal fallback.
- **G3 — Data isolation**. Verify the disjoint whole-trajectory splits, nested calibration memberships, independent random streams, fitting-only standardization, and frozen provenance before opening the test sets.
- **G4 — Plant validity**. Verify the isolated RK4 plant and sensor equations, the matched noise-free control, and the ID and OOD parameter domains. Disclose realized lateral excitation.
- **G5 — Reference coverage**. Verify scheduled scan identity and rejection, prohibit gap bridging, and report scheduled, accepted, and rejected reference intervals by split and trajectory with rejection reasons. Keep latent-state results secondary.
- **G6 — Baseline fairness**. Use the same nominal estimator, interval operator, accepted intervals, and input windows across the applicable comparisons. Select Ridge regularization by the frozen validation rule.
- **G7 — Training and export**. Verify the architecture, deterministic update budgets and digests, all 15 final ONNX exports, and parity on the frozen window and edge-case checks.
- **G8 — Evaluation integrity**. Lock the validation selection before test access and apply the frozen trajectory metrics, drift windows, paired bootstrap, and confirmatory decision rule. MLP superiority is not a Definition of Done prerequisite.
- **G9 — ROS integration**. Verify all three modes, fail-fast startup, observable fallback, pose integration, authoritative publication, historical and new tests, unchanged smoke test, and the timing gate.
- **G10 — Hardware readiness**. Verify the versioned schema, synthetic bag round-trip, irregular-timestamp overlap fixtures, and the prospective IMU packet-loss requirement.
- **G11 — Publication**. Publish results, evidence, coverage and limitations with the required labels and disclosures, including when the outcome is negative or inconclusive.

### Required disclosures

Label every E4-SIM table and figure exactly `E4-SIM — synthetic pre-hardware evaluation.`

Pre-hardware simulation disclosure. E4-SIM is a controlled synthetic experiment conducted before the acquisition of physical calibration trajectories. All motion trajectories, actuator perturbations, inertial measurements, LiDAR odometry observations, alignment scores and missing-data events used for scientific evaluation are generated in simulation. No result reported by E4-SIM constitutes evidence of physical-robot odometry accuracy.

Plant-model limitation. VEH-1+ is a reduced-order synthetic vehicle and sensor model. Its actuator, drag, tire-compliance, friction, bias, noise and dropout distributions are preregistered engineering assumptions. They have not been identified from the physical vehicle. The simulated low-battery and low-friction domain represents a controlled distribution shift whose correspondence to physical operating conditions remains unverified.

Reference limitation. The primary odometry metric measures agreement with a simulated, noisy LiDAR odometry reference after extrinsic compensation. The experiment does not validate a physical LiDAR scan matcher, establish ground-truth accuracy, or demonstrate that the synthetic alignment-quality model reproduces real scan-matching failures. Noise-free simulated state is retained exclusively for secondary diagnostic analysis.

Generalization limitation. The comparison between Nominal, Ridge and ResidualOdomNet is conditional on the frozen simulation plant, trajectory distribution, calibration subsets, sensor assumptions and experimental protocol. Results from one nested calibration sequence do not establish generalization across arbitrary calibration collections, physical vehicles, battery states or road surfaces.

Deployment limitation. ROS 2 integration, ONNX parity and measured inference latency establish software behavior only within the documented execution environment. They do not establish hard real-time guarantees, physical sensor synchronization, embedded-target performance, safe vehicle operation or successful physical deployment.

Semester 2 validation requirement. Physical RQ3 validation requires independently acquired rosbag2 trajectories, verified IMU timing and axis conventions, measured sensor extrinsics, independently assessed LiDAR odometry quality, whole-trajectory data separation and a new prospective hardware evaluation protocol. The final estimator used in E5 shall be selected from hardware evidence. E4-SIM alone cannot authorize that selection.
