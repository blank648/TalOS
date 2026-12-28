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
