# CCR05-04 · E1-v2 and E2

**Supervisor:** Prof. dr. Radu Tudor Ionescu.

Execution commit `a024c9aa73ced4589b0493c5a2f03f8c13f5c0d2`. Shared historical benchmark reused identically from CCR-04. Policies used `D2/train` normalization and checkpoint mask `[3]`, with zero DART noise during evaluation.

## RQ1 and G-BC

**RQ1 — Inconclusive.** At `N = 5` and `u = 1201`, the paired `Curriculum − Uniform` differences in seed order `0–4` are `+22.00, -2.00, +56.00, -20.00, -14.00 pp`. The mean is `+8.40 pp`, with a paired 95% percentile bootstrap confidence interval of `[-14.00, +35.20] pp` (`10,000` replicates, `rng=0`).

**G-BC — `DAgger: CUT`.** At `N = 5` and `u = 3603`, the ratio between mean `Uniform` physical success and expert physical success is `0.8800`, above the preregistered threshold of `0.80`.

## Results

Each policy was evaluated on 50 scenarios at `N = 2`, 50 at `N = 5`, and 80 at `N = 10`. Per-regime rates pool all five training seeds. The "Episodes" column reports the denominator. First-contact values are percentages of all episodes; an episode can experience a contact followed by deadlock or timeout for remaining agents. Normalized time is the mean completion-time ratio up to the final arrival, computed over all pairs in which both the policy and the expert physically succeeded, including in the aggregate rows.

### E1-v2 at `u = 1201`

| N | Regime | Episodes | Physical success | Success ∧ admissible | `admissibility_violation` | Wall | Robot–robot | Simultaneous | Deadlock | Timeout | Normalized time | Eligible pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | expert | 50 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 50 |
| 2 | Curriculum | 250 | 96.40% | 88.00% | 8.40% | 0.80% | 1.60% | 0.00% | 1.20% | 0.00% | 0.9811 | 241 |
| 2 | Uniform | 250 | 92.40% | 85.20% | 7.20% | 0.40% | 2.80% | 0.00% | 4.40% | 0.00% | 0.9955 | 231 |
| 2 | Anti | 250 | 98.40% | 92.40% | 6.00% | 0.40% | 1.20% | 0.00% | 0.00% | 0.00% | 0.9722 | 246 |
| 5 | expert | 50 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 50 |
| 5 | Curriculum | 250 | 72.40% | 58.40% | 18.80% | 4.00% | 22.00% | 0.00% | 6.00% | 0.00% | 0.9495 | 181 |
| 5 | Uniform | 250 | 64.00% | 48.40% | 18.40% | 4.80% | 15.60% | 0.00% | 19.20% | 0.00% | 0.9738 | 160 |
| 5 | Anti | 250 | 73.60% | 60.40% | 16.80% | 10.80% | 12.40% | 0.00% | 9.20% | 2.40% | 0.9604 | 184 |
| aggregate | expert | 100 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 100 |
| aggregate | Curriculum | 500 | 84.40% | 73.20% | 13.60% | 2.40% | 11.80% | 0.00% | 3.60% | 0.00% | 0.9675 | 422 |
| aggregate | Uniform | 500 | 78.20% | 66.80% | 12.80% | 2.60% | 9.20% | 0.00% | 11.80% | 0.00% | 0.9866 | 391 |
| aggregate | Anti | 500 | 86.00% | 76.40% | 11.40% | 5.60% | 6.80% | 0.00% | 4.60% | 1.20% | 0.9672 | 430 |

### E1-v2 at `u = 3603`

| N | Regime | Episodes | Physical success | Success ∧ admissible | `admissibility_violation` | Wall | Robot–robot | Simultaneous | Deadlock | Timeout | Normalized time | Eligible pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | expert | 50 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 50 |
| 2 | Curriculum | 250 | 97.60% | 88.40% | 9.20% | 0.80% | 1.60% | 0.00% | 0.00% | 0.00% | 0.9825 | 244 |
| 2 | Uniform | 250 | 98.80% | 89.20% | 9.60% | 0.40% | 0.80% | 0.00% | 0.00% | 0.00% | 0.9838 | 247 |
| 2 | Anti | 250 | 98.80% | 89.20% | 9.60% | 0.80% | 0.40% | 0.00% | 0.00% | 0.00% | 0.9845 | 247 |
| 5 | expert | 50 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 50 |
| 5 | Curriculum | 250 | 84.00% | 64.00% | 20.80% | 0.80% | 15.20% | 0.00% | 4.80% | 0.00% | 0.9350 | 210 |
| 5 | Uniform | 250 | 88.00% | 67.60% | 21.60% | 1.20% | 10.80% | 0.00% | 3.60% | 0.00% | 0.9480 | 220 |
| 5 | Anti | 250 | 85.20% | 69.20% | 17.60% | 0.80% | 14.00% | 0.00% | 4.80% | 0.00% | 0.9438 | 213 |
| aggregate | expert | 100 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 100 |
| aggregate | Curriculum | 500 | 90.80% | 76.20% | 15.00% | 0.80% | 8.40% | 0.00% | 2.40% | 0.00% | 0.9605 | 454 |
| aggregate | Uniform | 500 | 93.40% | 78.40% | 15.60% | 0.80% | 5.80% | 0.00% | 1.80% | 0.00% | 0.9669 | 467 |
| aggregate | Anti | 500 | 92.00% | 79.20% | 13.60% | 0.80% | 7.20% | 0.00% | 2.40% | 0.00% | 0.9657 | 460 |

### E2 on `heldout_n10` at `u = 3603`

| N | Regime | Episodes | Physical success | Success ∧ admissible | `admissibility_violation` | Wall | Robot–robot | Simultaneous | Deadlock | Timeout | Normalized time | Eligible pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | expert | 80 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1.0000 | 80 |
| 10 | Curriculum | 400 | 21.25% | 10.25% | 36.50% | 4.75% | 73.75% | 0.00% | 29.25% | 1.00% | 0.8783 | 85 |
| 10 | Uniform | 400 | 29.25% | 14.25% | 35.25% | 3.25% | 67.50% | 0.00% | 25.50% | 0.50% | 0.9336 | 117 |
| 10 | Anti | 400 | 24.00% | 12.25% | 33.00% | 2.50% | 73.50% | 0.00% | 28.50% | 1.00% | 0.9121 | 96 |

## Secondary Contrasts

| Split | u | N | Contrast | Per-seed differences (pp) | Mean (pp) |
|---|---:|---|---|---|---:|
| rollout_eval | 1201 | 2 | Curriculum − Uniform | +4.00, +2.00, +16.00, -2.00, +0.00 | +4.00 |
| rollout_eval | 1201 | 2 | Curriculum − Anti | +0.00, -2.00, -4.00, -2.00, -2.00 | -2.00 |
| rollout_eval | 1201 | 5 | Curriculum − Anti | +18.00, -6.00, +8.00, -32.00, +6.00 | -1.20 |
| rollout_eval | 1201 | aggregate | Curriculum − Uniform | +13.00, +0.00, +36.00, -11.00, -7.00 | +6.20 |
| rollout_eval | 1201 | aggregate | Curriculum − Anti | +9.00, -4.00, +2.00, -17.00, +2.00 | -1.60 |
| rollout_eval | 3603 | 2 | Curriculum − Uniform | -2.00, +0.00, +0.00, +0.00, -4.00 | -1.20 |
| rollout_eval | 3603 | 2 | Curriculum − Anti | -2.00, -2.00, -2.00, +2.00, -2.00 | -1.20 |
| rollout_eval | 3603 | 5 | Curriculum − Uniform | -12.00, -2.00, +2.00, -2.00, -6.00 | -4.00 |
| rollout_eval | 3603 | 5 | Curriculum − Anti | -4.00, -2.00, -2.00, -2.00, +4.00 | -1.20 |
| rollout_eval | 3603 | aggregate | Curriculum − Uniform | -7.00, -1.00, +1.00, -1.00, -5.00 | -2.60 |
| rollout_eval | 3603 | aggregate | Curriculum − Anti | -3.00, -2.00, -2.00, +0.00, +1.00 | -1.20 |
| heldout_n10 | 3603 | 10 | Curriculum − Uniform | -1.25, -6.25, -5.00, -18.75, -8.75 | -8.00 |
| heldout_n10 | 3603 | 10 | Curriculum − Anti | +0.00, -2.50, -7.50, -3.75, +0.00 | -2.75 |

## Learning Curves

![Mean physical success across seeds as a function of gradient updates](success_vs_updates.png)

[Figure in PDF format](success_vs_updates.pdf) · [Per-episode results](summary.json)
