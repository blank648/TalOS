# CCR-08 preregistration — D3 and E1-topo

The sole thesis coordinator is **Prof. dr. Radu Tudor Ionescu**. This document freezes the ASTRA-approved revisions R1–R12 and gates G0–G9 for CCR08-01 through CCR08-04. All new tracked prose, docstrings, titles and legends must be strictly English.

## R1 — Governance, isolation and precedence

Work on branch `c3/ccr08-d3` from base and main merge base `d552f4a264a5ad46e5ad5f82eed712d02882a61a`. ASTRA audited the pre-sanitization base `023321aa6185498a81c9a87060852d1903d5fd7c`. All 16 R11 scientific and registry single-file locks and the R11 collection locks remain byte-identical on `d552f4a`, the public-repository sanitization commit. Verify tracked historical inputs against Git and local-only scientific artifacts against the frozen SHA-256 values.

Commit A adds only `thesis/experiments/e1_topo/prereg_ccr08.md` and has the sanitized base as its unique parent. Commit B has A as its unique parent and changes only `thesis/tools/dod.py` and `thesis/tools/dod_registry.yaml`. Commit C has B as its unique parent and appends the clean CCR08-01 PASS from B to `thesis/status/dod_log.jsonl`. Final read-only verification covers both CCR-08 and historical CCR-07. Every official generation, training, export, evaluation and reporting run records its execution commit, the preregistration commit and its digest, and satisfies strict Git ancestry `A < execution_commit <= HEAD`. A merge into `main` requires separate authorization.

The official locations relative to `thesis/` are `data/d3/`, `runs/e1_topo/` and `results/e1_topo/`. Before the initial official write, confirm all three are absent from reachable Git history, the index and the filesystem, including ignored paths. CCR08-01 performs zero dataset generation, zero training and zero policy or expert evaluations. Stop on a dirty or incorrect starting base, a lock mismatch, an occupied output destination or an ambiguous contract requirement.

## R2 — D3 composition, quotas and seed allocation

Collect only fresh `D3/train` trajectories. The 4-way cells use the frozen WORLD-1 sampler, expert, observations and simulator. Use fresh seeds, trajectories and normalization independently of D2.

| Topology | N=1 | N=2 | N=3 | N=4 | N=5 | Total | Seed base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3-way | 350 | 120 | 84 | 49 | 46 | 649 | 13,000,000 |
| 4-way | 350 | 120 | 84 | 49 | 46 | 649 | 14,000,000 |
| 5-way | 350 | 120 | 84 | 49 | 46 | 649 | 15,000,000 |

There are 1,947 accepted episodes across 15 cells. Source the three seed bases exclusively from `configs/dataset_d3.yaml`. Each base starts a half-open interval of width 1,000,000. For `N in {1..5}` and `0 <= i < 200,000`, use `seed(T, N, i) = B_T + 5*i + (N - 1)` and `ep_id = seed`. Increase `i` independently per cell.

Require disjointness from every 1,000,000-wide historical interval in `configs/sim.yaml` and `configs/topologies.yaml` (bases 1, 2, 3, 4, 9, 11 and 12 million). Check every attempted D3 seed, including rejected candidates, against all D0, D1 and D2 episode IDs, all D2 attempt IDs, all `ccr05_scenarios.json` IDs and all attempt IDs in both `results/e0_topo/benchmark.json` and `results/e0_topo/summary.json`. Every intersection must be empty.

## R3 — Geometry, distributions and admission

| Topology | Geometry b | Primary deadline | Two agents | Five agents | Maneuver probabilities |
| --- | ---: | --- | ---: | ---: | --- |
| 3-way | 1.40 m | 30 + 9N s | 48 s | 75 s | (1/3, 1/3, 1/3) |
| 4-way | 1.40 m | 30 + 9N s | 48 s | 75 s | (1/2, 1/4, 1/4) via WORLD-1 |
| 5-way | 2.00 m | 30 + 15N s | 60 s | 105 s | (0, 1/2, 1/2) |

For 5-way, record a diagnostic snapshot of the same episode at `30 + 9N s`. Use the primary deadline exclusively for eligibility. Use `dt = 0.02 s` (50 Hz), 10 Hz scan holding, 10 s deadlock detection, `head_gap = 0.10 m`, `queue_spacing = 0.52 m` and inclusive 6.0 m V2V range. At every grant decision, require `H <= 4`, at least one clean composed landmark ray and all simultaneous grant candidates represented in the held three-slot V2V observation. Preserve the 5-way `build_obs56` sentinel and use genuine topology geometry throughout. Use an isolated D3 topology sampler for `N in {1..5}` with the CCR-07 draw order and exact parity at `N in {2, 5}`.

## R4 — DART collection and replacement

Run one nominal expert episode per candidate. Eligibility for DART replay requires admission and physical success by the primary deadline. Replay from the identical initial state with a fresh topology-matched expert. For episode seed `e` and agent `a`, use `rng = np.random.default_rng([e, a, 0, 0xDA47])`, `sigma_delta_rad = 0.08` and `window_ticks = 10`. Draw one standard Gaussian on the first policy call in each reached window `tick // 10`, including while stopped. Let `eps` be that draw scaled by `sigma_delta_rad`. Apply it only when the clean speed is at least 0.02 m/s.

Record clean target `act = (v*, delta*)` with `v* = 0 if v < 0.02 else min(v, 0.50)` and `delta* = clip(delta, -0.4614, 0.4614)`. Apply `delta_app = clip(delta + 1_{v>=0.02}*eps, -0.4614, 0.4614)`. Set `obs56[4]` to the previous applied steering and `obs56[3]` to the actual previous speed.

Accept a DART trajectory only if admitted, collision-free and physically successful by the primary deadline. Reject deadlocks and timeouts. Disclose selection bias from conditioning on successful DART trajectories. Replace each rejected trajectory using the next `i` in the same cell. A seed is attempted once. Allow `max_attempts = 128` per acceptance and at most `3 * quota` candidates cumulatively per cell. Preserve the failure record if a cap prevents completing the quota. Publish full per-attempt nominal and DART logs and the following rates for each cell. Use canonical cell and attempt order and require deterministic results regardless of worker count.

- `r_nominal = (# nominal inadmissible) / (# candidates)`
- `r_DART = (# rejected DART collections) / (# DART collections)`
- `r_total = 1 - (# accepted) / (# candidates)`

## R5 — DATA-1 alignment and pooled normalization

Retain rows exactly when `tick % 5 == phase_for_agent(episode_seed, agent_id)` and `tick * 0.02 >= start_delay[agent_id]`, including equality. The unique row key is `(ep_id, agent_id, tick)`. Preserve the DATA-1 shapes and dtypes.

| Field | dtype and shape | Meaning |
| --- | --- | --- |
| obs56 | float32[56] | Raw observation |
| act | float32[2] | Clean action target |
| scan360 | uint16[360] | Held scan |
| nbrs_all | float32[9,6] | Topology-aware scan-time geometry |
| ep_id | int32 | Episode ID |
| agent_id | uint8 | Agent ID |
| tick | int32 | Simulator tick |
| C | float32 | Diagnostic only |

Record topology exclusively in the episode inventory and keep it out of PolicyNet inputs. Limit every shard to 50,000 frames. Compute `data/d3/norm.json` in float64 over all retained D3/train frames in canonical shard and row order before any balancing. Use population standard deviation and serialize 1 for a zero standard deviation. Set `v_max = 0.50` and `delta_max = 0.4614`. Apply `z = (obs56 - mean) / where(std == 0, 1, std)` and then `z[..., 3] = 0.0`. Use `masked_obs_indices = (3,)` and `obs_transform_version = "zscore-mask-v1"`. Keep `obs56[0]` active throughout training, checkpoint use and ONNX inference.

## R6 — CUR-TOPO matched-budget schedule

Phase 1 changes topology order alone. There is zero intra-topology difficulty ordering. With `F_{T,N}` retained frames per cell and `B = 256`, compute `m_N = min_{T in {3,4,5}} floor(F_{T,N} / 256)`. Require `m_N > 0` for every `N in {1..5}`. Compute `K = sum_{N=1}^5 m_N`, `|L| = 3K` and `U = 3|L| = 9K` from frozen D3. Values 1201 and 3603 from historical training do not set the new budget.

For each `s in 0..4`, create one advancing `np.random.Generator(np.random.PCG64(s))`. Traverse topology order 3, 4, 5 and ascending N from 1 to 5. Start with ascending global frame indices for each cell, shuffle once without replacement and keep the first `256 * m_N` indices. Concatenate each topology's five selections, shuffle the combined topology pool and reshape it into K complete 256-frame batches, giving `L_3, L_4, L_5`. Let `L = L_3 + L_4 + L_5`. Draw `pi_c` first and `pi_u` second from the same generator.

| Regime | Phase 1 | Phase 2 |
| --- | --- | --- |
| Curriculum | L_3, L_4, L_5 | pi_c(L), pi_c(L) |
| Uniform | pi_u(L) | pi_c(L), pi_c(L) |
| Anti | L_5, L_4, L_3 with internal block order preserved | pi_c(L), pi_c(L) |

Every selected frame appears exactly three times in every regime. The Phase-1 boundary is completed update `u = |L|`. Before training, publish retained and omitted frame counts for every cell and numerical `m_N`, `K`, `|L|` and `U`.

## R7 — Training, consumption digests and ONNX exports

Train 15 MODEL-1 PolicyNet runs, one per regime and seed `0..4`. Use `56->128->64->2`, ReLU, Sigmoid speed and tanh steering, 15,682 parameters, MSE on normalized actions and `AdamW(lr=1e-3, weight_decay=1e-4)`. Use batch size 256, deterministic CPU FP32 and one Torch thread. Set `init_seed = batch_seed = s`, start each triplet from identical scratch weights, retain continuous optimizer state and use fixed training length and constant learning rate. Save checkpoints at `round(k*U/10)` for `k=1..10` and at `|L|`, deduplicated.

Record the consumed `[U, 256]` indices. Verify `initial_weights_sha256` over little-endian float32 bytes in `state_dict()` iteration order, `batch_sequence_hash` over row-major little-endian int64 bytes, `batch_multiset_hash` over the concatenation of lexicographically sorted 256-int64 batch byte strings across all U rows, and `phase2_sequence_hash` over rows `|L|..U-1` encoded like the sequence.

Export `u = |L|` and `u = U` for all 15 policies. The 30 ONNX models use opset 17, dynamic batch size and the interface raw `obs56` to physical actions. Audit all exports on the fixed 32 canonical D3 frames per cell (480 total), with `max_abs_err <= 1e-5` for batch 1 and dynamic batches, exact invariance to perturbing `obs56[3]`, a change greater than `1e-5` on perturbing `obs56[0]` by its norm scale, finite outputs and sidecar provenance.

## R8 — Frozen evaluation matrix and metrics

Evaluate all 15 policies at both `u = |L|` and `u = U` on six lots of 50 scenarios each for `N in {2, 5}` per topology. Use `results/e0_topo/benchmark.json` for 3-way and 5-way and `experiments/e1_curriculum/ccr05_scenarios.json` for 4-way. Evaluate 4-way `heldout_n10` (80 scenarios, 120 s deadline) at `u = U` only. Use both `passthrough` and `aegis_z1_follow` for 390 policy blocks and 20,400 policy episodes over 380 distinct scenarios, paired against frozen expert references. Use raw PyTorch eval mode with gradients disabled, zero DART noise, zero training updates, zero re-admission, zero reordering and zero exclusions.

Publish per-seed and pooled physical success, admissibility violation, success and admissible, deadlock, timeout, and first contact by `wall`, `robot_robot` and `simultaneous`. Calculate `veto_tick_rate` over post-start active ticks (zero in passthrough), `veto_episode_rate` and paired completion-time ratio, using null when there are zero eligible completion-time pairs. Report the 5-way short-deadline diagnostics at `30 + 9N` seconds separately.

## R9 — RQ1-topo hypothesis and contrasts

**RQ1-topo**. Under identical training data exposure, initialization and optimization budgets, does increasing topology order improve physical success relative to both Uniform and Anti on the five-way topology and across the three training topologies?

The eight primary paired physical-success contrasts use N=5 in passthrough, scopes 5-way and the 3+4+5-way pool (150 scenarios per seed), checkpoints `|L|` and U, and Curriculum minus Uniform and Curriculum minus Anti. Use each of the 64 combinations of both modes, N=2 and N=5, 3-way, 4-way, 5-way and the 3+4+5-way pool, both checkpoints, and both comparisons. The 56 combinations outside the primary set and the four 4-way heldout_n10 combinations at U (both modes and both comparisons) are secondary. There are 68 contrasts in total.

Compute the unrounded paired deltas in float64 in seed order 0 through 4. Use the paired 95% bootstrap with `np.random.default_rng(0).integers(0, 5, size=(10_000, 5))`, bootstrap sample means and linear [2.5, 97.5] percentiles. Use `Curriculum advantage` when `lo > 0`, `Curriculum disadvantage` when `hi < 0` and `Inconclusive` otherwise. A joint positive RQ1-topo finding requires positive lower bounds on all eight primary contrasts. A checkpoint-specific positive finding requires positive lower bounds on all four primary contrasts for that checkpoint.

## R10 — Historical comparison, retention and limitations

Compare the final update U by matched seed against the frozen E1-v2 update 3603 with zero historical reruns. Use `results/e2_topo/summary.json`, `results/e1_v2/summary.json` and `results/c3_shield_sim2d/summary.json`. The supplementary `results/e3/summary.json` reference applies only to 4-way, N=2, `aegis_z1_follow`, Uniform, with `model == "BC"` and 247/250. For Curriculum and Anti in that cell, publish `N/A — no frozen reference`.

Use the following descriptive engineering checks for final Curriculum at U in aegis_z1_follow. Count simultaneous first contact in both applicable categories.

| Cell and measurement | Criterion | Frozen reference |
| --- | --- | --- |
| 4-way N=5 physical success | >= 236/250 | 248/250 |
| 4-way N=10 physical success | >= 331/400 | 351/400 |
| 5-way N=5 physical success, positive gain | >= 186/250 | 185/250 |
| 5-way N=5 physical success, recovery | >= 223/250 | |
| 5-way N=5 wall or simultaneous first contact | <= 5/250 | 8/250 |
| 5-way N=5 robot-robot or simultaneous first contact | <= 5/250 | 47/250 |

The five paired training seeds provide limited inferential resolution. Bootstrap intervals condition on the fixed expert-admitted scenarios and do not capture the full uncertainty from scenario sampling, admission, dataset collection or topology selection. Ten thousand bootstrap replicates improve numerical stability without increasing the number of independent training seeds.

D3 contains all three evaluated topologies. The experiment assesses generalization to unseen scenarios within those topologies. It cannot establish zero-shot transfer to an unseen topology.

The 3-way and 4-way evaluations use primary deadlines of 48 and 75 seconds for two and five agents. The 5-way evaluation uses 60 and 105 seconds. Geometry, maneuver distributions, deadline budgets and admission probabilities differ across topologies.

Successful DART collection conditions the training distribution on recoverable expert trajectories. Admission and rejection statistics must accompany all performance claims.

The historical E1-v2 comparison changes training data, normalization and potentially optimization budget. It is a descriptive comparison of training pipelines. The matched E1-topo triplets isolate the effect of Phase-1 topology ordering under the specified schedule.

## R11 — SHA-256 and Git locks

For a collection, sort the POSIX relative paths and take SHA-256 of the UTF-8 concatenation of `f"{lowercase_sha256}  {relative_posix_path}\n"` records with two spaces and LF. Reject symlinks, path escapes, missing paths, duplicates and extras. Hash ordered scenario seed lists as compact JSON integer arrays with separators `(",", ":")` and no trailing newline.

File paths in this table are relative to `thesis/`. The registry lock applies to the complete base registry blob and its exact bytes as the prefix of the active registry.

| File | SHA-256 |
| --- | --- |
| `configs/sim.yaml` | `f69423551bbdb36be7aebe3035c4b01d8e295a6078cefc7f3d60ef8a3c86df09` |
| `configs/topologies.yaml` | `b19d293cf4ce9ac8ac6e8cdc25fb9088a50553394b3a37135c72e9139dc3f11e` |
| `sim2d/world.py` | `4cceb9a11f331bd7805422c068543250b280d4ec51eac675b3130c7bd1911d1d` |
| `data/d2/manifest.json` | `11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16` |
| `data/d2/norm.json` | `5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb` |
| `runs/e1_v2/training.json` | `1f6bc07879314ab3d6185c2def182b07feead0eff94fbb720c417ab97414185d` |
| `experiments/e1_curriculum/ccr05_scenarios.json` | `b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224` |
| `experiments/e2_topo/prereg_ccr07.md` | `048a7594bd025657670686c64ef5295fa22318cabed9b2e22dcc2336028935f5` |
| `experiments/e2_topo/amendment_ccr07a.md` | `ccf97f70399bf81a94bdf24b187a0556581246c491edc72077a510e2ccf6dbc3` |
| `results/e0_topo/benchmark.json` | `1da0949a1f7e6b7ab06eac15a91dec9fe2586d11bf8e6a405bf1679f2f38c34a` |
| `results/e0_topo/summary.json` | `ee0c48d1275c7bdeb7b5561dba14efcd5835586615cd1a71ee80441cca3f8615` |
| `results/e1_v2/summary.json` | `e2672eb2fbbd32f4651259e5b9fbc8d6830dc199046b8938a7dedb8e51606b6f` |
| `results/c3_shield_sim2d/summary.json` | `56b50ef1090e18e58a24cc6b1d4a54135c5bf04ebc88772fce9dbc8a723321e7` |
| `results/e2_topo/summary.json` | `58eff44b92eeab27db4f96b20359514456f63462b9fda20b3fdb344b840d8863` |
| `results/e3/summary.json` | `e1a5485090d5c4acbf727fab54373cc4137cb46b6e7f6efd24890197cfa8d6f9` |
| `tools/dod_registry.yaml` | `5da73761118f09a93c2c384441bf00b4979a824499d554cc88b7e7566f3b190b` |

Collection paths are relative to `thesis/` except where marked.

| Collection | Files | SHA-256 |
| --- | ---: | --- |
| data/d0 | 22 | `4e131a57edbfb28ccb6b773e7b9ed27684a9ee0f52dd81d87709adabc9b640d4` |
| data/d1 | 22 | `e3a13be8637be7f2318343df2a82ac5d3924852386795be8afe8323d51b4620e` |
| data/d2 | 11 | `3f212e8d808dfb9263ce32bbf1e32febf5de06fdb74727bd6ccd981996447bb2` |
| results/e0_topo | 2 | `3018c0e89d9030c050b13b69b004810af44d539fe4119771ceb684afc79d8408` |
| results/e2_topo | 6 | `9f17a72312fc129515d8304331ecb760e706793a0c1e0ed8db3f4f15d8881274` |
| All historical E1-v2 .pt checkpoints | 165 | `295bd6a66345d105c1de3a5c0282529d104923da5f485e5f1333a1e250b28676` |
| Final E1-v2 checkpoints at u=3603 | 15 | `6efaae5821bb7e417d0497701d9df0da2b1c5fd6dbecdc4caa01e81096e5e354` |
| Six prior preregistrations and amendments | 6 | `71730a08d838b9d0d0f4bb4357ff71e2582428e0e05e5fb242c7d1888014992d` |
| workspace/src/talos_core (repository-relative) | 12 | `c6ec29d23c79ae5f81e1ac2f889e9beeb5dc240dc16736ca053b9d9592a18e73` |

The six historical documents are `experiments/e1_curriculum/{prereg.md,prereg_ccr04.md,prereg_ccr05.md}`, `experiments/e2_topo/{amendment_ccr07a.md,prereg_ccr07.md}` and `experiments/e3_distillation/prereg_ccr06.md`. The compiled `talos_py` extension has SHA-256 `f2fe8a9a0230379d6d05d897a176206a69475fb272a2c59a10a617463f8bbfad`. Compare the tracked contents of `iclp/**` and `sa_labs/**` against base `d552f4a264a5ad46e5ad5f82eed712d02882a61a`.

Require `refs/tags/milestone-2026-12-05` to resolve directly to `81a50a77724f6111acb71702749b39326df78a4e` and `refs/tags/s1-main-2026-12-03` to resolve directly to `4de179d775eed24dd21fc5eccd35d6b85fc31a51`. Require direct ancestry of historical C2 commit `32030855a80c65692937fd875b08bac68edff551` (CCR05_BASE) in `d552f4a`. The public-repository sanitization intentionally deleted `refs/tags/ubc-2026-12-15`. Require the ref to remain absent. It must not be recreated.

## R12 — Executable Definition of Done

CCR08-01 checks 1–10 across governance, preregistration, frozen integrity, registry, language and command parsing. CCR08-02 checks 1–14 across simulator compatibility, historical feasibility, acquisition and dataset validity. CCR08-03 checks 1–11 across matched exposure, training, provenance and export validation. CCR08-04 checks 1–11 across evaluation provenance and order, metrics, contrasts, historical comparisons and the English report. Negative, mixed and inconclusive scientific outcomes pass whenever methodological assertions pass. Any provenance, scenario-order, schedule or metric discrepancy is a methodological FAIL.

R12.5 binds CCR-07 to the exact 43-entry snapshot at `d552f4a264a5ad46e5ad5f82eed712d02882a61a:thesis/tools/dod_registry.yaml`, which must be the exact byte prefix of the active registry. The preceding 39-entry CCR-07 prefix remains frozen inside that snapshot. The active self-test and CCR-08 validate 47 unique tickets. CCR08-01 requires no local planning files. Check new tracked diff prose and parsed Python AST docstrings for English and parse the downstream shell and embedded Python commands without executing them.

## Mandatory gates G0–G9

- `G0 — Governance`: Isolated Commit A, 47-ticket registry, `CCR08-01 PASS` -> Block generation
- `G1 — Frozen integrity`: All `R11` locks, ancestry and destination checks pass -> Block all official writes
- `G2 — Simulator compatibility`: Geometry, observation, admission, expert and DART regression checks pass for all three topologies and all five fleet sizes -> Block official collection
- `G3 — Historical feasibility`: Recompute the frozen `CCR-07a` gate from the existing `E0` records, including the 40% five-way `N=5` nominal ceiling and 20% ceilings for the other historical cells -> Block collection
- `G4 — D3 acquisition`: Every quota reached within 128 attempts per acceptance and the cumulative `3 * quota` cell limit -> Stop collection and preserve the failure record
- `G5 — DART viability`: Conditional DART rejection `<= 50%` per cell, zero accepted collisions, deadlocks or timeouts (and flag/disclose any `r_nominal` exceeding the historical `CCR-07a` nominal ceiling) -> Block training
- `G6 — Dataset validity`: Complete deterministic replay, normalization, alignment, seed and manifest audits pass -> Block training
- `G7 — Matched exposure`: All `m_N > 0`, five valid triplet plans, exact equal exposure and published numerical `K`, `|L|`, and `U` before training -> Block training
- `G8 — Training integrity`: All 15 runs and 30 ONNX exports satisfy `CCR08-03` -> Block official evaluation
- `G9 — Evaluation integrity`: Complete frozen matrix, verified metrics and reproducible contrasts -> Block scientific acceptance
