# CCR-07 preregistration — E2-topo zero-shot topology generalization

Prof. dr. Radu Tudor Ionescu is the sole thesis supervisor and issued the GO-AHEAD on 2026-12-21. The ASTRA audit issued **APPROVE WITH REVISIONS** on 2026-12-22. Revisions R1–R10 below bind CCR07-02 through CCR07-04. The branch is `c3/ccr07-topo`, with audited base `14e9bba86aa8193d8276719cba6c3b3f13870248` and main merge base `dfa2803d531786079238c3a3bf8767ae73ca04c8` (`dfa2803`).

E2-topo applies frozen E1-v2 policies to a 3-way T-junction and a 5-way regular star with zero re-training. Isolate the experiment from `WORLD-1`, `obs56-v1`, `talos_core`, `D0`–`D2`, the frozen `E1-v2` checkpoints, prior preregistrations, and the existing C1–C3 tests. Use English for all new documents, code prose, reports, plot titles, and legends.

## R1 — Exact geometry and 26 legal routes

Use the outward unit normal `n_i = (cos θ_i, sin θ_i)` and left normal `l_i = (-sin θ_i, cos θ_i)`. The lane width is `w = 0.50 m`, right-hand lane offset is `h = w/2 = 0.25 m`, arm length is `A = 3.00 m`, stop-line offset is `d_line = 0.2455 m`, and approach depth is `d_app = 1.20 m`. Inbound and outbound lane points at longitudinal coordinate `s` are `s n_i + h l_i` and `s n_i - h l_i`, respectively. Join the route tangentially to the arm segments at `s = b`. The external endpoints are at `s = b + A`.

For a non-straight route from arm `i`, use the signed shortest separation `α` from its outward heading to the exit-arm outward heading. The center is `C = b n_i + b tan(α/2) l_i`, the radius is `R = |b tan(α/2) - h|`, the signed heading change is `Δψ = α - sgn(α) π`, and arc length is `L_arc = R |Δψ|` with `Δψ` in radians. Diametrically opposite arms (180°) use a straight segment.

### Three-way T-junction

The active arms are `(E, S, W)` in clockwise order. Use `b = 1.40 m` and `Z1 = [-1.40, 1.40]^2`. For each active arm and `ε ∈ {-1, +1}`, join `M = b n_i + ε w l_i` to `F = (b + A) n_i + ε w l_i` and to the plaza corner `V = b n_i + ε b l_i`. The north arm is sealed by the continuous wall `(-1.40, 1.40) -> (1.40, 1.40)`. There are 13 wall segments and 4 landmark segments.

| Route | Maneuver | Sweep | Radius (m) | Plaza length (m) |
|---|---|---:|---:|---:|
| E -> W | Straight | 0° | inf | 2.800000 |
| E -> S | Left | +90° | 1.65 | 2.591814 |
| S -> E | Right | -90° | 1.15 | 1.806416 |
| S -> W | Left | +90° | 1.65 | 2.591814 |
| W -> E | Straight | 0° | inf | 2.800000 |
| W -> S | Right | -90° | 1.15 | 1.806416 |

### Five-way regular star

Index the clockwise arms by `i = 0..4`, with `θ_i = -72° * i` and arm 0 facing east. Use `b = 2.00 m` and `Z1 = {p : n_i · p <= 2.00 for all i}`. In counterclockwise order, `v_k = (2 / cos 36°) (cos(36° + 72° k), sin(36° + 72° k))` for `k = 0..4`.

| Vertex | x (m) | y (m) |
|---|---:|---:|
| 0 | 2.000000000 | 1.453085056 |
| 1 | -0.763932023 | 2.351141009 |
| 2 | -2.472135955 | 0.000000000 |
| 3 | -0.763932023 | -2.351141009 |
| 4 | 2.000000000 | -1.453085056 |

For each arm and `ε ∈ {-1, +1}`, use `M = b n_i + ε w l_i`, `F = (b + A) n_i + ε w l_i`, and `V = b n_i + ε b tan 36° l_i`. Add segments `M -> F` and `M -> V` for 20 wall segments total. The landmark adds 4 segments.

Each entry arm `i` has the following four legal circular-arc routes, giving 20 routes. Every radius is at least 1.15 m.

| Exit | Sweep | Radius (m) | Arc length (m) |
|---|---:|---:|---:|
| `(i-1)%5` | -108° | 1.203085056 | 2.267761904 |
| `(i+1)%5` | +108° | 1.703085056 | 3.210239700 |
| `(i-2)%5` | -36° | 5.905367074 | 3.710451564 |
| `(i+2)%5` | +36° | 6.405367074 | 4.024610829 |

## R2 — Landmark placement, rank, visibility, and clearance

For the 3-way topology, sample the axis-aligned 0.10 × 0.10 m landmark uniformly from NE, SE, and SW in that order. Exclude NW so every active arm has rank 1 with probability 1/3. Each rank sequence below runs from rank 1 through rank 3.

| Variant | Center (m) | Rank sequence | Empty-plaza rays E / S / W |
|---|---|---|---|
| NE | (0.75, 0.75) | E, S, W | 7 / 3 / 2 |
| SE | (0.75, -0.75) | S, W, E | 6 / 7 / 3 |
| SW | (-0.75, -0.75) | W, E, S | 2 / 6 / 7 |

For the 5-way topology, sample `j ∈ {0..4}` uniformly. Place the rotated 0.10 × 0.10 m square at `p_j = 1.38 n_j + 0.74 l_j` with corners `p_j ± 0.05 n_j ± 0.05 l_j`. Define `rank(i, j) = 1 + ((i - j) mod 5)`.

| Variant | Empty-plaza rays from arms 0 / 1 / 2 / 3 / 4 |
|---|---|
| 0 | 7 / 3 / 2 / 2 / 5 |
| 1 | 5 / 7 / 3 / 2 / 2 |
| 2 | 2 / 5 / 7 / 3 / 2 |
| 3 | 2 / 2 / 5 / 7 / 3 |
| 4 | 3 / 2 / 2 / 5 / 7 |

Require at least two empty-plaza landmark rays at every stop pose for every variant, including all 25/25 five-way stop-line pairs. With `Δs <= 0.0005 m` and `ρ = sqrt(0.2195^2 + 0.1115^2)`, use `d_continuous >= d_sampled - (1 + ρ / R) * (Δs / 2)`. For `R = inf`, the subtraction is `1 * Δs / 2`. Require continuous clearance of at least 0.050 m to walls and 0.048 m to the landmark across all 26 routes and every landmark variant.

## R3 — Generalized OBS-1 adapter and scan integrity

Apply `select_neighbors_k` in this exact order.

1. Construct chassis-centred footprints using the actual map dimensions (`chassis_offset = 0.090`, `length = 0.259`, `width = 0.223`).
2. Classify inbound and outbound lanes using the actual arm normals (`n_i`, `l_i`, `w = 0.50`, `along >= b`, directional cosine `> 1e-12`). The inclusive lateral ranges for `c · l_i` are `[0, w]` inbound and `[-w, 0]` outbound.
3. Include the ego when identifying each inbound queue head.
4. Identify the ego's nearest inbound leader and outbound leader before distance filtering.
5. Compute Euclidean chassis-centre distances.
6. Retain candidates at distance `<= 6.0 m` (exact `6.0 m` included and the next float above `6.0 m` excluded).
7. Remove non-head inbound vehicles except the immediate inbound leader.
8. Remove fully exited outbound vehicles except the immediate outbound leader, where `e_rear = (L * (f · n_i) + W * |f · l_i|) / 2` and full exit requires `c · n_i - e_rear > b + 1e-12`.
9. Sort by `(distance, agent_id)`.
10. Retain at most three (`<= 3`).

Follow the tie-breaking in `obs.cpp:35–63, 87–125`. The inbound head minimizes `(along, agent_id)`. The immediate inbound leader maximizes `(along, agent_id)` among strictly closer inbound vehicles. The immediate outbound leader minimizes `(along, agent_id)` among strictly farther outbound vehicles. Final neighbor order is ascending `(distance, agent_id)`.

On 3-way and 4-way maps pass the genuine `MapSpec` after preselection. Require exact native neighbor selection and complete observation parity for geometrically valid states inside open corridors or the plaza. Exclude artificial states beyond the sealed north wall.

On the 5-way map pass the preselected neighbors to the unmodified `talos_py.build_obs56()` with `builder_map = talos_py.MapSpec(b=1e6, w=0.50, chassis_offset=0.090, length=0.259, width=0.223)`. Assert that the preselected ordered IDs equal the native sentinel selector's ordered IDs, including adversarial in-plaza states. Admission uses those same ordered IDs. Use genuine geometry for physics, raycasting, priority, and admission.

Raycast all physical walls and the landmark. Include **all** other robot footprints in the virtual LiDAR scan. Apply `select_neighbors_k` only to V2V slots. Preserve the shared physical/virtual noise sample and clipping, 10 Hz scan and 50 Hz control, held `obs56[5:]`, per-tick `obs56[:5]`, and the `SeedSequence(...).spawn(...)` allocation from `sim.py:217–230, 271–319`.

## R4 — Generalized shield, priority, and expert

With base-link position `p`, heading unit vector `f`, and left vector `l_f`, use `front_to_stop_line = p · n_i + 0.2195 (f · n_i) - 0.1115 |l_f · n_i| - (b + d_line)` with tolerance `1e-12`.

Apply full convex-polygon SAT to Z1 using all polygon edge normals and the vehicle axes `f` and `l_f`. On each axis `a`, define `z_min = min_k(a · v_k)`, `z_max = max_k(a · v_k)`, and `e = (L/2)|a · f| + (W/2)|a · l_f|`. The intervals are separated exactly when `a · c + e < z_min - 1e-12` or `a · c - e > z_max + 1e-12`. Never apply square symmetry to the pentagon.

Along the route tangent `t` with heading `ψ` and deviations `β_E, β_L`, use the `Follow` bumper gap `g = (p_L - p_E) · t - 0.2195 cos β_E - 0.0395 cos β_L - 0.1115 (|sin β_E| + |sin β_L|)`. Use `follow_gap = 0.25 m`, `stop_clearance = 0.03 m`, `comfort_decel = 0.8 m/s^2`, `tau_v = 0.30 s`, `dt = 0.02 s`, and `veto_tol = 1e-9`. Apply `v_out = min(v_policy, v_stop, v_follow)` and `delta_out = delta_policy`. A veto is `v_out < v_policy - 1e-9`.

Keep `GeometricPriority` separate from `select_neighbors_k`. Geometric priority uses base-link longitudinal progress, strict `0 < lateral <= w`, and eliminates ambiguous equal-progress heads. Isolate expert route projection for arbitrary signed arc sweeps and preserve the original WORLD-1 expert.

## R5 — Seeds, scenario sampling, and admission

Put topology bases in `thesis/configs/topologies.yaml`. Use `topo_3way: 11_000_000` and `topo_5way: 12_000_000`, each with the half-open range `[B, B + 1_000_000)`. These ranges are disjoint from each other and the five existing million-wide ranges in `sim.yaml`. For `0 <= i < 250,000`, try candidates in increasing `i`.

| Fleet size | Official E2-topo | Independent E0-topo |
|---|---|---|
| 2 | `B + 2i` | `B + 500,000 + 2i` |
| 5 | `B + 2i + 1` | `B + 500,000 + 2i + 1` |

Draw from `default_rng(episode_seed)` in this order. Draw the landmark variant, then `sigma_drift ~ U[0, 0.15)`. For each agent in order `0..N-1`, draw a uniform active entry arm, a uniform legal exit, then `start_delay ~ U[0, 3.0)` seconds. For entries use `(E, S, W)` or `(0, 1, 2, 3, 4)`. For exits use that topology's same arm order with the entry removed, giving probability 1/2 or 1/4 per legal exit. Set `head_gap = 0.10 m` and `queue_spacing = 0.52 m`.

The candidate straight/left/right mix shifts from WORLD-1's `0.50/0.25/0.25` to `1/3, 1/3, 1/3` on 3-way and `0, 1/2, 1/2` on 5-way before admission. Report maneuver class as a secondary diagnostic.

At every grant decision, require at least one clean composed landmark ray and all other grant candidates in each candidate's held three-slot V2V observation. Check admission independently of expert physical success. The number of simultaneous grant candidates has the structural limit `H <= 4`. Five simultaneous grant candidates cannot meet the three-slot requirement. On the 5-way approach, the 6.0 m V2V limit gives `g_max ≈ 0.769464 m`. Log every attempt and rejection cause. Freeze one official common lot of 50 expert-admitted scenarios per topology and fleet size with its full attempt and rejection history. Replay each frozen lot in its recorded order without re-admission, substitution, or reordering. Keep all policy-side admissibility violations in the denominator.

## R6 — Independent E0-topo feasibility gate

Collect 200 admitted episodes in each of the four independent `(topology, N)` cells, totaling 800 admitted episodes, using `max_attempts = 128` per admission. At the primary deadline `T_max(N) = 30 + 9N` seconds (48 s for N=2 and 75 s for N=5), require each cell to satisfy all of the following.

| Measure | Gate per cell |
|---|---|
| Physical success | At least 98% (196/200) |
| Collisions | 0 |
| Deadlock | 0 |
| Timeout | At most 2% (4/200) |
| Rejection rate | `rejected / (admitted + rejected) <= 0.20` |

Continue expert timeouts separately for diagnosis to `30 + 15N` seconds (60 s for N=2 and 105 s for N=5). Evaluate the gate only at the primary deadline. If any cell fails at that deadline, block CCR07-03 and require an explicit CCR amendment before any policy rollout.

## R7 — Evaluation matrix and frozen four-way reference

Evaluate the 15 frozen E1-v2 checkpoints (`Curriculum`, `Uniform`, and `Anti` × seeds `0..4`) exclusively at `u = 3603`. Use frozen D2 normalization, apply only mask `[3]` after z-scoring, call `eval()`, and use zero training and zero DART noise. Evaluate both topologies, `N ∈ {2, 5}`, and both `passthrough` and `aegis_z1_follow` on the same 50 scenarios per topology and fleet size. The matrix has 120 policy cells and 6,000 policy episodes, plus 200 official expert reference episodes.

Use the frozen `results/e1_v2/summary.json` for 4-way passthrough and `results/c3_shield_sim2d/summary.json` for the frozen 4-way shielded reference. Mark **4-way, N=2, aegis_z1_follow** as **N/A — no frozen reference**. Zero 4-way reruns are permitted.

Physical success means all agents finish before or at the primary deadline without collision. Report physical success, admissibility violation, success with admissibility, deadlock, timeout, and first contact (`wall`, `robot_robot`, or `simultaneous` when both occur on the first contact tick). Keep the original lot denominator for each policy cell. Compute veto tick rate over active agent ticks, report veto episode rate, and require zero passthrough vetoes. Use the mean ratio of policy to expert completion time over pairs that both physically succeed. Report the eligible pair count and mark normalized time unavailable when that count is zero.

## R8 — Binding re-training decision

Apply the following criteria separately to the 3-way and 5-way `Curriculum, N=5, aegis_z1_follow` cells pooled across five training seeds (250 episodes per topology). Use unrounded counts and the frozen 4-way reference `S_4 = 0.992`.

1. Physical success `S_T >= 0.80` (at least `200/250`).
2. `S_4 - S_T <= 0.10` (`S_T >= 0.892`, at least `223/250`).
3. First contact `wall` or `simultaneous` `<= 0.02` (at most `5/250`).
4. First contact `robot_robot` or `simultaneous` `<= 0.02` (at most `5/250`).

Return `"NO RE-TRAINING REQUIRED"` if and only if both topologies satisfy all four criteria and all methodological checks pass. Otherwise return `"MULTI-TOPOLOGY RE-TRAINING RECOMMENDED"`. An E0-topo or provenance failure is a methodological `FAIL`. Both verdict literals can pass the reporting DoD when they match the recomputed result and all methodological checks pass.

## R9 — Sixteen paired OOD contrasts

For each of the eight topology × fleet size × mode combinations compute `Curriculum - Uniform` and `Curriculum - Anti` in percentage points on physical success. Publish five paired differences in seed order 0 through 4, their mean, and a 95% percentile bootstrap interval, using the following exact calculation per contrast.

```python
deltas = np.asarray(by_seed_pp, dtype=np.float64)
assert deltas.shape == (5,)
draws = np.random.default_rng(0).integers(0, 5, size=(10_000, 5))
replicates = deltas[draws].mean(axis=1)
mean_pp = float(deltas.mean())
lo, hi = np.percentile(replicates, [2.5, 97.5], method="linear")
```

Use `"Curriculum advantage"` if `lo > 0`, `"Curriculum disadvantage"` if `hi < 0`, and `"Inconclusive"` otherwise.

> The paired bootstrap resamples five matched training seeds while conditioning on each fixed set of 50 expert-admitted scenarios. The resulting intervals have limited resolution and may underestimate uncertainty arising from scenario selection and admission. Ten thousand bootstrap replications improve numerical stability but do not increase the number of independent training seeds. These intervals should be interpreted as exploratory evidence.

## R10 — Provenance, SHA-256 locks, and output isolation

Commit A contains only this file and has the unique parent `14e9bba86aa8193d8276719cba6c3b3f13870248`. Require `Commit A < execution_commit <= HEAD` by Git ancestry. Record the execution commit, preregistration commit and SHA-256, frozen input digests, and the talos_py extension version and binary SHA-256. Check the prior preregistrations, talos_core tree, C1–C3 tests, D0–D2 inventories, and all 15 checkpoints individually against the frozen inputs. Verify each checkpoint's regime, seed, update 3603, D2 norm, mask `(3,)`, and transform `zscore-mask-v1`.

| Repository-relative protected file | SHA-256 |
|---|---|
| `thesis/data/d2/manifest.json` | `11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16` |
| `thesis/data/d2/norm.json` | `5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb` |
| `thesis/runs/e1_v2/training.json` | `1f6bc07879314ab3d6185c2def182b07feead0eff94fbb720c417ab97414185d` |
| `thesis/sim2d/world.py` | `4cceb9a11f331bd7805422c068543250b280d4ec51eac675b3130c7bd1911d1d` |
| `workspace/src/talos_core/src/obs.cpp` | `c3f9d5474b8367e6d623976a07fb5c785f5d239d8d4daa85922a8438f605c3e3` |
| `thesis/talos_py/bindings.cpp` | `437439aa6bc5e614a99d0337c57c7124f90439285d279d1d635afe8e41bb9219` |
| `thesis/results/e1_v2/summary.json` | `e2672eb2fbbd32f4651259e5b9fbc8d6830dc199046b8938a7dedb8e51606b6f` |
| `thesis/results/c3_shield_sim2d/summary.json` | `56b50ef1090e18e58a24cc6b1d4a54135c5bf04ebc88772fce9dbc8a723321e7` |
| `thesis/experiments/e1_curriculum/ccr05_scenarios.json` | `b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224` |

For tree and collection digests, sort by thesis-relative POSIX path and hash the UTF-8 bytes of the concatenated records `f"{lowercase_file_sha256}  {thesis_relative_posix_path}\n"`. Each record uses two ASCII spaces and ends with LF. Resolve the 15 final checkpoint paths through the frozen C3 shield summary and E1-v2 training inventory.

| Thesis-relative tree or collection | File count | SHA-256 |
|---|---:|---|
| E1-v2 final checkpoints, `u=3603` | 15 | `6efaae5821bb7e417d0497701d9df0da2b1c5fd6dbecdc4caa01e81096e5e354` |
| `data/d2` | 11 | `3f212e8d808dfb9263ce32bbf1e32febf5de06fdb74727bd6ccd981996447bb2` |
| `results/e1_v2` | 4 | `3356680f2aaf47c0b6ad2940f5653b37555590b1af8452dc94241b6352bd2e91` |
| `results/c3_shield_sim2d` | 2 | `094e4b602bedcc7b9157548b536b523bd87b5085a7a8120f02d776a29813a3e4` |

Official destinations under `thesis/` are `runs/e2_topo/`, `results/e2_topo/`, and `results/e0_topo/`. Before the initial official write, require `runs/e2_topo*`, `results/e2_topo*`, and `results/e0_topo*` to be absent in reachable Git history, the index, and the filesystem. Reject symlinks and path escapes. Subsequent consumers verify provenance and exact ordered scenario replay against the frozen benchmark. Require all protected artifacts to remain unchanged.
