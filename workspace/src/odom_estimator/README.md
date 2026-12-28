# Odometry estimator

The default `nominal` mode runs from stamped applied commands. The `ridge`
and `mlp` modes add learned longitudinal and lateral residuals after ten
consecutive valid ticks. Both require `norm_path`. Ridge takes `ridge_path`.
MLP takes `mlp_path` and `mlp_metadata_path` from the same CCR-09 export.
Model and clock settings are read-only after startup. The frozen lag constant
for learned modes is 0.30 s.

`/imu/data` carries a stamped `sensor_msgs/Imu`.
`/imu/linear_accel` carries a stamped `geometry_msgs/Vector3Stamped`.
They share a clock with the stamped applied commands. With
`tick_origin_ns=-1`, the first IMU stamp establishes the 20 ms lattice
phase. An explicit `tick_origin_ns` selects a fixed lattice for replay.
The scheduler allows 10 ms after each acquisition tick for transport.
The estimator matches exact headers at the midpoint and end of the interval
and holds the command effective at its start. Delayed or missing pairs
break the learned history. The default nominal mode uses the 50 Hz
clock even if IMU messages never arrive.

`/talos/odom_est` publishes body-frame twist and integrated pose with
`odom` and `base_link` frame IDs. The reliable
`/talos/odom_est/diagnostics` topic carries the current estimator status
and the cumulative `nominal_fallback_ticks` counter.

The package-local Python reference generator replays the audited
CCR09-02 trajectories and the CCR09-03 checkpoint. The Humble
`test/run_g9.sh` runner builds and tests the workspace, runs the
bringup smoke test and records parity, live graph and timing evidence.
The timing samples include stamped input ingestion, window reduction,
model inference and pose integration. The live DDS test checks the
ROS interfaces and single-publisher chain with the D3 policy and AEGIS.
