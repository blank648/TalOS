# C3-01 · Diagnostic of First Admissibility Violation

Prepared for discussion with **Prof. dr. Radu Tudor Ionescu**.

Out of 500 replayed episodes, 106 exhibited an admissibility violation. In 89 of those 106 episodes, temporary loss of landmark visibility was the sole violated condition. In 101 of the 106 episodes, all five robots still completed their routes without contact.

## Reproduction of E1-v2 Results

We replayed in `sim2d` the 50 ordered scenarios from the frozen CCR-05 `rollout_eval` lot (`N = 5`) for each of the 10 policies (`Uniform` and `Curriculum`, seeds `0–4`), using the checkpoints at update `3603` listed in `runs/e1_v2/training.json`. Policies used `D2/train` normalization and mask `[3]` with zero DART noise. Each simulation continued after its first violation.

Every cell below reports a rate over 50 episodes. All 20 rates match `by_n["5"]` in `results/e1_v2/summary.json` exactly. For all 500 policy–scenario pairs, the individual physical-success flag, admissibility-violation flag, and first-contact category match identically.

| Policy seed | Uniform · success | Uniform · violation | Curriculum · success | Curriculum · violation |
|---:|---:|---:|---:|---:|
| 0 | 94% | 20% | 82% | 24% |
| 1 | 78% | 26% | 76% | 18% |
| 2 | 84% | 18% | 86% | 26% |
| 3 | 90% | 24% | 88% | 24% |
| 4 | 94% | 20% | 88% | 12% |
| **Pooled by regime** | **88.0%** | **21.6%** | **84.0%** | **20.8%** |

## Cause and Timing of First Contact

The unit of analysis is the episode. For each episode with a violation, we classified the first `EpisodeResult.admission_failure` record. The first three rows partition episodes by violation cause, and the last four rows partition them by the timing of the first physical contact over the full episode.

| Classification | Uniform (54) | Curriculum (52) | Total (106) |
|---|---:|---:|---:|
| Invisible landmark only | 46 | 43 | 89 |
| Missing neighbors only | 8 | 9 | 17 |
| Both conditions | 0 | 0 | 0 |
| Contact before violation | 0 | 1 | 1 |
| Contact at the same tick | 0 | 0 | 0 |
| Contact after violation | 3 | 1 | 4 |
| No contact, physical success | 51 | 50 | 101 |

## When and Where Violations Occur

For `N = 5`, the maximum horizon is `75 s` (`3,750` ticks of `20 ms`). The horizon fraction is the zero-indexed violation tick divided by `3,750`. Thirds split at ticks `1,250` and `2,500`, inclusive of the interval starting at each boundary.

| Metric | Uniform | Curriculum | Total |
|---|---:|---:|---:|
| Min / median / max tick | 409 / 595.5 / 1,668 | 407 / 542.5 / 2,160 | 407 / 547.5 / 2,160 |
| Horizon %, min / median / max | 10.91 / 15.88 / 44.48 | 10.85 / 14.47 / 57.60 | 10.85 / 14.60 / 57.60 |
| First / second / final third (episodes) | 49 / 5 / 0 | 47 / 5 / 0 | 96 / 10 / 0 |
| Evaluated agent intersects central zone `Z1` at that tick | 0 | 0 | 0 |

## Missing Neighbors

In 89 episodes, `len(missing_heads)` was `0`; in the remaining 17 episodes, it was `1`. Geometry was measured at `scan_tick` because the simulator holds observations between 10 Hz scans. For occlusion checking, we tested whether a third robot's footprint intersected the line segment from the LiDAR to the missing neighbor's chassis center. Robots immobilized by collisions remain in the scene.

| Missing-neighbor metric | Uniform | Curriculum | Total |
|---|---:|---:|---:|
| Missing neighbors | 8 | 9 | 17 |
| Line segment blocked by a third robot | 0 | 0 | 0 |
| Center-to-center distance > 6 m limit | 0 | 0 | 0 |
| Observed distance range (m) | 3.69–3.86 | 2.67–3.80 | 2.67–3.86 |

Admissibility tests whether the neighbor is present in the V2V list produced by `select_neighbors`. All 17 missing neighbors were inside the 6 m range with an unobstructed line of sight, yet were excluded from the selected list. The selector applies lane and queue-position filters and retains at most three candidates. This diagnostic does not decompose the individual contribution of each selection rule and does not assign an optical cause to landmark visibility loss.

**Conclusion.** In this benchmark lot, temporary loss of landmark visibility accounts for 84.0% of first violations (`89/106`). Violations occur predominantly in the first third of the horizon (`96/106`), and in all 106 cases the evaluated agent lies outside central zone `Z1`. Only four episodes exhibit a subsequent physical contact. The 101 contact-free physical successes show how frequently policies complete their routes despite transiently violating an observability admissibility condition.
