# E4-SIM residual odometry

E4-SIM — synthetic pre-hardware evaluation.

**Sole thesis coordinator**  Prof. dr. Radu Tudor Ionescu

E4-SIM addresses the pre-hardware simulation component of RQ3. It tests agreement with independently generated simulated LiDAR odometry for a nominal estimator, interval-fitted Ridge, and ResidualOdomNet (MLP).

## Simulation results

The experiment used 90 synthetic trajectories with one second of warm-up and 60 scored seconds each. Calibration was nested at K = 5, 10 and 20. Whole trajectories were assigned to Calibration, Validation, ID test or OOD test before fitting. The noise-free matched VEH-1 control was evaluated separately.

The primary metric is reference-interval displacement error divided by interval duration, combined as RMSE within each trajectory and averaged equally across trajectories in a split. MLP scores average seeds 0–4 within a trajectory. Quality and validity masks are shared across estimators.

At K = 20, Validation provisionally selected Ridge (K = 20). MLP had to reduce Validation RMSE by at least 5% relative to Ridge to displace it. Ridge (K = 10) had the lowest descriptive Validation RMSE across sizes (0.034409 m/s).

The sole confirmatory ID K = 20 contrast was inconclusive. MLP minus Ridge was +0.00002844 m/s (paired 95% CI [-0.00052196, +0.00052699] m/s, relative reduction -0.08%). The 5% reduction and strictly negative upper confidence bound were both required. The bootstrap used 10,000 paired trajectory resamples with seed 24000000.

Ridge had a descriptive small-K advantage on ID test. MLP RMSE was 7.12% and 3.78% higher than Ridge at K = 5 and K = 10, respectively.

For the synthetic OOD shift, MLP at K = 20 reduced RMSE by 7.55% relative to Ridge (difference -0.00711279 m/s, descriptive paired 95% CI [-0.00815161, -0.00614247] m/s). All OOD comparisons and other secondary results are descriptive.

**Mean trajectory interval RMSE (m/s)**

E4-SIM — synthetic pre-hardware evaluation.

| Estimator | Validation | ID test | OOD test |
| --- | --- | --- | --- |
| Nominal (K = 0) | 0.036015 | 0.037631 | 0.107879 |
| Ridge (K = 5) | 0.035068 | 0.036805 | 0.104202 |
| MLP (K = 5) | 0.036948 | 0.039425 | 0.105444 |
| Ridge (K = 10) | 0.034409 | 0.035826 | 0.098714 |
| MLP (K = 10) | 0.035315 | 0.037180 | 0.096737 |
| Ridge (K = 20) | 0.034487 | 0.035774 | 0.094152 |
| MLP (K = 20) | 0.034736 | 0.035803 | 0.087039 |

**Ridge regularization selected on Validation**

E4-SIM — synthetic pre-hardware evaluation.

| K | Lambda | Accepted fitting intervals |
| --- | --- | --- |
| 5 | 1.0 | 2700 |
| 10 | 1.0 | 5422 |
| 20 | 0.01 | 10822 |

**K = 20 regime and directional metrics (m/s)**

E4-SIM — synthetic pre-hardware evaluation.

| Split | Estimator | Longitudinal | Lateral | Steady | Transient | Stationary |
| --- | --- | --- | --- | --- | --- | --- |
| ID test | Nominal | 0.030411 | 0.021674 | 0.037634 | 0.037527 | 0.029346 |
| ID test | Ridge | 0.028522 | 0.021347 | 0.035782 | 0.035712 | 0.029475 |
| ID test | MLP | 0.028481 | 0.021524 | 0.035857 | 0.035640 | 0.029609 |
| OOD test | Nominal | 0.105563 | 0.021979 | 0.111523 | 0.098161 | 0.029817 |
| OOD test | Ridge | 0.091579 | 0.021583 | 0.097033 | 0.086506 | 0.029979 |
| OOD test | MLP | 0.084225 | 0.021637 | 0.089221 | 0.081287 | 0.030100 |

Steady intervals contain only ticks whose preceding 1.00 s of applied commands meet the preregistered speed and steering thresholds. Stationary intervals are a subset of steady intervals. Drift uses six scheduled windows per trajectory starting at 0, 10, 20, 30, 40 and 50 s. Eligible windows have valid endpoints and contributing windows, and integration continues through intermediate scan dropouts.

**K = 20 ten-second drift (m)**

E4-SIM — synthetic pre-hardware evaluation.

| Split | Estimator | Eligible windows | Mean | Median | p95 | Latent mean (secondary) | Latent median | Latent p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | Nominal | 49 | 0.098837 | 0.066388 | 0.348670 | 0.098120 | 0.063502 | 0.348259 |
| Validation | Ridge | 49 | 0.098613 | 0.082267 | 0.210790 | 0.097856 | 0.080743 | 0.211545 |
| Validation | MLP | 49 | 0.095619 | 0.077208 | 0.205074 | 0.095223 | 0.071132 | 0.204993 |
| ID test | Nominal | 158 | 0.158954 | 0.129248 | 0.380247 | 0.158357 | 0.129860 | 0.378599 |
| ID test | Ridge | 158 | 0.141322 | 0.114984 | 0.311602 | 0.140683 | 0.115988 | 0.312256 |
| ID test | MLP | 158 | 0.136485 | 0.122936 | 0.300460 | 0.135880 | 0.121105 | 0.298966 |
| OOD test | Nominal | 167 | 0.872462 | 0.872409 | 1.312633 | 0.872072 | 0.872275 | 1.311845 |
| OOD test | Ridge | 167 | 0.745622 | 0.738683 | 1.142546 | 0.745214 | 0.736762 | 1.141522 |
| OOD test | MLP | 167 | 0.686801 | 0.669105 | 1.119310 | 0.686388 | 0.670686 | 1.119455 |

**Scheduled LiDAR interval coverage**

E4-SIM — synthetic pre-hardware evaluation.

| Split | Scheduled | Accepted | Rejected | Missing endpoint | Low score | Steady accepted | Transient accepted | Stationary accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Calibration | 12000 | 10822 | 1178 | 501 | 694 | 7742 | 3080 | — |
| Validation | 6000 | 5378 | 622 | 265 | 369 | 3861 | 1517 | 473 |
| ID test | 18000 | 16217 | 1783 | 751 | 1050 | 11548 | 4669 | 1427 |
| OOD test | 18000 | 16151 | 1849 | 753 | 1115 | 11541 | 4610 | 1411 |

The matched control accepted 600 of 600 scheduled intervals. Rejection reason counts can overlap. The machine-readable summary records all rejection reasons, per-trajectory denominators, eligible drift windows, and secondary latent diagnostics.

Realized lateral excitation was mild. The ideal kinematic demand used a small fraction of the defined friction scale even in the OOD domain. These latent measurements describe the simulated trajectories.

**Realized lateral excitation (secondary)**

E4-SIM — synthetic pre-hardware evaluation.

| Domain | 100 Hz scored samples | Variable | RMS | Median | p95 | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ID | 360000 | Absolute lateral acceleration (m/s²) | 0.061096 | 0.004357 | 0.158245 | 0.202216 | 0.303645 |
| ID | 360000 | Absolute lateral velocity (m/s) | 0.003409 | 0.000141 | 0.008351 | 0.012970 | 0.017611 |
| ID | 360000 | Absolute demand / friction scale | 0.007962 | 0.000534 | 0.020902 | 0.026000 | 0.031736 |
| OOD | 180000 | Absolute lateral acceleration (m/s²) | 0.034391 | 0.002168 | 0.088574 | 0.107741 | 0.242516 |
| OOD | 180000 | Absolute lateral velocity (m/s) | 0.004131 | 0.000165 | 0.010607 | 0.017906 | 0.018949 |
| OOD | 180000 | Absolute demand / friction scale | 0.013704 | 0.000827 | 0.033594 | 0.046648 | 0.060834 |

## ROS 2 integration measurements

The recorded integration used ROS 2 Humble, Ubuntu 22.04.5 LTS, aarch64, a Release build, and ONNX Runtime 1.23.2. Colcon passed all 59 tests, including 50 historical tests and 9 estimator tests, with zero errors, failures or skips. The unchanged smoke check passed at 49.99 Hz. The live MLP chain observed a single authoritative odometry publisher, matching observation twist, and applied-command feedback.

The maximum ONNX export parity error across 15 models was 5.96e-07. The maximum ROS parity error across residual, twist and pose checks was 8.94e-08. Timing used 500 warm-up ticks and 10,000 timed ticks per mode. The measured p99 was below 1 ms in every mode, with no deadline misses above 20 ms.

**ROS 2 per-tick latency (ms)**

E4-SIM — synthetic pre-hardware evaluation.

| Mode | Median | p95 | p99 | Maximum | Misses >20 ms | Maximum <1 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal | 0.000167 | 0.000167 | 0.000209 | 0.004583 | 0 | Yes |
| Ridge | 0.000208 | 0.000209 | 0.000250 | 0.013709 | 0 | Yes |
| Mlp | 0.001833 | 0.001875 | 0.002375 | 0.007042 | 0 | Yes |

## Future Semester 2 hardware validation

The ODOM-1 adapter reads finalized ROS 2 Humble SQLite3 recordings with no ROS runtime. It records header acquisition and SQLite receipt timestamps, joins scans to independent LiDAR poses and quality, and rejects missing or ambiguous reference data. It applies measured static extrinsics for sensor-origin poses or bypasses compensation for body-origin poses. The interval operator weights each contributing tick by its intersection with the scan interval. The prospective IMU-2 gate requires strictly less than 1% loss of expected paired packets.

The adapter was verified with synthetic bags and irregular timestamps. Physical validation still depends on verified clocks, axes, measured extrinsics and independent reference quality, followed by a prospective whole-trajectory protocol. Hardware evidence will determine the E5 estimator.

## Figures

### Calibration size and Validation RMSE

E4-SIM — synthetic pre-hardware evaluation.

![Calibration size and Validation RMSE. E4-SIM — synthetic pre-hardware evaluation.](calibration_curve.png)

Validation RMSE across nested calibration sizes. Nominal uses no calibration. [Download PDF](calibration_curve.pdf)

### Steady, transient and stationary motion

E4-SIM — synthetic pre-hardware evaluation.

![Steady, transient and stationary motion. E4-SIM — synthetic pre-hardware evaluation.](steady_transient.png)

K = 20 comparison using the preregistered motion classification. [Download PDF](steady_transient.pdf)

### Ten-second endpoint drift

E4-SIM — synthetic pre-hardware evaluation.

![Ten-second endpoint drift. E4-SIM — synthetic pre-hardware evaluation.](drift_10s.png)

K = 20 endpoint errors against the noisy LiDAR reference for eligible windows. [Download PDF](drift_10s.pdf)

### ID and OOD transfer

E4-SIM — synthetic pre-hardware evaluation.

![ID and OOD transfer. E4-SIM — synthetic pre-hardware evaluation.](ood_transfer.png)

The sole confirmatory contrast is ID at K = 20. The other intervals are descriptive. [Download PDF](ood_transfer.pdf)

### LiDAR reference coverage and rejection

E4-SIM — synthetic pre-hardware evaluation.

![LiDAR reference coverage and rejection. E4-SIM — synthetic pre-hardware evaluation.](reference_rejection.png)

Counts for missing endpoints and low scores can overlap. [Download PDF](reference_rejection.pdf)

### ROS 2 integration latency

E4-SIM — synthetic pre-hardware evaluation.

![ROS 2 integration latency. E4-SIM — synthetic pre-hardware evaluation.](latency.png)

Recorded ROS 2 integration timing. The vertical scale is logarithmic. [Download PDF](latency.pdf)

## Provenance and reproducibility

The report was generated on clean execution commit `6d777904e056673217582e9743d19106e938ed3b`. The publication reuses the audited dataset, frozen Validation selection, held-out evaluation and ROS 2 integration records. No model was refitted for publication.

- Registration base `51fe8cd317a82378e2231c397764948dd1a10819`
- Preregistration commit `a7d79395b7d7828d822498b5e248f76cbde850f4`
- Registry commit `882d7050ca2dc511e44cc6a093e80cf02bdb2ba4`
- Preregistration SHA-256 `d82175074942f27e08ab76817946410b6e23d85a96d1658de358ab81e4a1e3b7`
- Dataset execution commit `92fcaa304ed084a9de3e1772a79eb0920971dd16`
- Training execution commit `137167f684588cd37956882effbc4256e25a3077`
- ROS integration execution commit `4a4fa89b4416507c3952b7bbecc860cc6459877e`
- Split definition SHA-256 `a6db21a974ea2c4ff88d52aa66aaa0d8501be42fdb399e97b9d067f0ed95bf00`
- Machine-readable summary SHA-256 `970f0e98aa51f634931709989c2526e61039db6e2fd384c19ad13957e687ea0e`

**Primary run records and SHA-256 digests**

E4-SIM — synthetic pre-hardware evaluation.

| Path under `thesis/runs/e4_odom_sim/` | SHA-256 |
| --- | --- |
| `manifest.json` | `477b46c01d4afceb4e18b1edca2b7b517b30e95887f4ea343fa48bf080bebb0a` |
| `training/manifest.json` | `4171a91175de2518bf9b3817b1b83efcfd11f5f45c5168cedff4c05ceba15e8c` |
| `training/selection.json` | `490e65a47ab55239e7b3081450eb0998fb3d66e81325d72ba1466962b7c7524e` |
| `training/evaluation.json` | `f0ad19e2f12d896460b70af185ce48022157fa3381ee0bbecccee85d1eaad3e3` |
| `training/receipt.json` | `0e4499b0269669cf37e59a8e177c3c32620f63d2de982f8351f2792659168ac2` |
| `onnx/manifest.json` | `1690fb9c10ab5ba2c805f5a0573c04089d3cb10638d0939cb768b786942574f2` |
| `ros/g9.json` | `acb5224274ec5a9b24a97788283fe04080b6d4cd6aab265d03069c2bbf204edc` |

The summary contains the full SHA-256 inventories for publication source, observed and latent archives, normalization artifacts, schedules, model exports, ROS evidence and all figure files. It also includes the historical DoD receipt commits, software versions and split definition.

- [Machine-readable summary](summary.json)
- [Frozen preregistration](../../experiments/e4_odom_sim/prereg_ccr09.md)
- [Reproduction and adapter instructions](../../experiments/e4_odom_sim/README.md)

## Required disclosures

Pre-hardware simulation disclosure. E4-SIM is a controlled synthetic experiment conducted before the acquisition of physical calibration trajectories. All motion trajectories, actuator perturbations, inertial measurements, LiDAR odometry observations, alignment scores and missing-data events used for scientific evaluation are generated in simulation. No result reported by E4-SIM constitutes evidence of physical-robot odometry accuracy.

Plant-model limitation. VEH-1+ is a reduced-order synthetic vehicle and sensor model. Its actuator, drag, tire-compliance, friction, bias, noise and dropout distributions are preregistered engineering assumptions. They have not been identified from the physical vehicle. The simulated low-battery and low-friction domain represents a controlled distribution shift whose correspondence to physical operating conditions remains unverified.

Reference limitation. The primary odometry metric measures agreement with a simulated, noisy LiDAR odometry reference after extrinsic compensation. The experiment does not validate a physical LiDAR scan matcher, establish ground-truth accuracy, or demonstrate that the synthetic alignment-quality model reproduces real scan-matching failures. Noise-free simulated state is retained exclusively for secondary diagnostic analysis.

Generalization limitation. The comparison between Nominal, Ridge and ResidualOdomNet is conditional on the frozen simulation plant, trajectory distribution, calibration subsets, sensor assumptions and experimental protocol. Results from one nested calibration sequence do not establish generalization across arbitrary calibration collections, physical vehicles, battery states or road surfaces.

Deployment limitation. ROS 2 integration, ONNX parity and measured inference latency establish software behavior only within the documented execution environment. They do not establish hard real-time guarantees, physical sensor synchronization, embedded-target performance, safe vehicle operation or successful physical deployment.

Semester 2 validation requirement. Physical RQ3 validation requires independently acquired rosbag2 trajectories, verified IMU timing and axis conventions, measured sensor extrinsics, independently assessed LiDAR odometry quality, whole-trajectory data separation and a new prospective hardware evaluation protocol. The final estimator used in E5 shall be selected from hardware evidence. E4-SIM alone cannot authorize that selection.
