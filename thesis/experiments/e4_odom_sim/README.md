# CCR09-02 execution

Run these commands from `thesis/` with the execution commit checked out and a clean Git status.

```sh
uv run python -B -m experiments.e4_odom_sim.official
uv run python -B tools/dod.py CCR09-02
```

The generator creates `runs/e4_odom_sim/` once. The top-level `manifest.json` is written after all artifacts pass generation checks. It records the versioned stream schema, source and artifact digests, split memberships, per-trajectory and split coverage, and secondary lateral-excitation summaries. An interval can have multiple rejection reasons. The scheduled scan IDs remain available across dropouts.

The observed archives contain the applied commands, IMU and LIA streams, and the LiDAR schedule and measurements. Reconstruct the tick windows and accepted reference intervals with `ml.odom.dataset.build_intervals()`. Separate latent archives contain ideal 100 Hz plant state and IMU values for secondary diagnostics. The noise-free matched VEH-1 control is stored separately from the 90 split trajectories.

The baseline freeze records the digests of the observed Calibration and Validation inputs and each of the baseline files before the held-out trajectories are generated. The pooled accepted-interval RMSE selects Ridge regularization. The validation artifacts also include each trajectory's RMSE and their arithmetic mean. A tick's IMU sample at a command boundary is measured from the integration step that just ended. The applied command for feature reduction is held from the start of the corresponding tick.

The read-only audit can also be run after committing the receipt.

```sh
uv run python -B -c 'from tools.dod import audit_ccr09_dataset; audit_ccr09_dataset()'
```

# CCR09-03 execution

Run these commands from `thesis/` on clean execution Commit 1.

```sh
uv run python -B -m experiments.e4_odom_sim.training
uv run python -B tools/dod.py CCR09-03
```

The runner uses the existing CCR09-02 manifest and verifies each dataset file
against it. Checkpoints, shuffled schedules, the Validation freeze, full
evaluation, and output digest inventory are under `runs/e4_odom_sim/training/`.
The Validation freeze precedes the first ID or OOD data read. The separate
`onnx/` directory holds each model and its provenance sidecar, the scored
parity windows with their source indices, and the per-model edge arrays.
The fixed integration fixture is `onnx/mlp_k20_s0.onnx`.

Training packs consecutive seeded PCG64 permutations into complete batches of 64
intervals. A batch that crosses a cycle boundary uses the next permutation.
PyTorch uses its default linear layer initialization with the training seed.
Model evaluation uses the final checkpoint of each seed. The aggregate MLP
row averages individual-seed trajectory RMSEs and, for drift, averages
individual-seed errors at each eligible trajectory window before pooling.
Size and split contrasts use the same paired bootstrap rule. The ID
`K=20` MLP–Ridge contrast is the sole confirmatory contrast.

The ONNX edge fixtures use accelerations of 3 m/s² for acceleration and
−3 m/s² for braking, 2 m/s² lateral acceleration and 2 rad/s yaw rate
for turns, with signs matching steering. The tiny perturbation alternates
positive and negative values. Real parity windows use scored ticks strictly
after the warm-up boundary, in split, trajectory seed, and tick order.

The read-only audit can also be run after committing the receipt.

```sh
uv run python -B -c 'from tools.dod import audit_ccr09_training; audit_ccr09_training()'
```

# CCR09-05 publication and Semester 2 adapter

Run the publication from `thesis/` on the clean CCR09-05 execution commit. It writes the report, summary and six figure pairs into `results/e4_odom_sim/`. The immutable CCR09-02 through CCR09-04 records must be present in `runs/e4_odom_sim/`. After committing the publication, run the DoD to append its receipt. The read-only audit can also run after committing the receipt.

```sh
uv run python -B -m experiments.e4_odom_sim.publication
uv run python -B tools/dod.py CCR09-05
uv run python -B -c 'from tools.dod import audit_ccr09_report; audit_ccr09_report()'
```

The bag adapter uses the existing thesis environment. It reads a finalized Humble recording with uncompressed SQLite3 storage, plain CDR1 serialization, `metadata.yaml`, and the listed `.db3` segments. It outputs `observed.npz` and `metadata.json` in a new directory. Code that needs already assembled tick windows and intervals can call `ml.odom.rosbag.ingest_rosbag2()` and use its returned `intervals` directly.

```sh
uv run python -B -m ml.odom.rosbag /path/to/bag /path/to/session.yaml /path/to/odom-session
```

The session YAML supplies the `BagConfig` fields. The clock endpoints cover the closed 50 Hz tick range in header nanoseconds. The IMU and LIA share the 100 Hz acquisition lattice. Packet loss uses the expected slots in `(tick_origin_ns, end_ns]`. A single missing input makes the pair missing. Frames on both IMU streams must be `base_link`, with axes and the reference point verified before recording. Applied commands are held causally by their header times.

```yaml
split: validation
session_id: session-001
battery_id: pack-001
surface_id: test-surface
clock_domain: robot_monotonic_ns
tick_origin_ns: 3000000000
end_ns: 5000000000
reference_topic: /scan_matcher/lidar_odometry
quality_topic: /scan_matcher/quality
reference_source: independent_lidar_scan_matching
reference_frame: lidar_odom
pose_frame: laser
lidar_frame: laser
max_scan_gap_ns: 170000000
quality_status: independent_lidar_scan_matching
quality_key: score
quality_sequence_key: scan_sequence
```

The reference is `nav_msgs/msg/Odometry` and quality is `diagnostic_msgs/msg/DiagnosticArray`. The configured status contains a score from 0 to 1 and a monotonic acquisition sequence that advances through dropouts. Alternatively, supply `scan_schedule_ns` with the exact ordered scan identities inside the analysis range. Association for both topics uses the `/scan` header stamp. The adapter rejects intervals touching a missing scan, missing or low-quality reference, invalid pose or invalid tick history. It also rejects gaps beyond `max_scan_gap_ns` or gaps revealed by the source sequence. SQLite record order is used to detect per-stream acquisition or receipt resets. Reset and packet-loss gate failures expose diagnostics through `BagGateError`.

For an odometry pose at the sensor origin, configure its child frame as `lidar_frame`. The adapter uses the planar transform chain from `base_link` in `/tf_static`. A `base_link` child selects the bypass. The acquisition setup must document that the reference and quality come from scan matching independent of the estimator under evaluation. Humble bag metadata cannot verify the publisher's algorithm or dependencies. The interface follows the upstream [LaserScan](https://raw.githubusercontent.com/ros2/common_interfaces/humble/sensor_msgs/msg/LaserScan.msg), [Odometry](https://raw.githubusercontent.com/ros2/common_interfaces/humble/nav_msgs/msg/Odometry.msg) and [DiagnosticStatus](https://raw.githubusercontent.com/ros2/common_interfaces/humble/diagnostic_msgs/msg/DiagnosticStatus.msg) definitions.
