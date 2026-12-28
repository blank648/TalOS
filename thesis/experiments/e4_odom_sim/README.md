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
