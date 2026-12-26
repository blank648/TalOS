# E1-topo frozen evaluation

Thesis coordinator **Prof. dr. Radu Tudor Ionescu**.

## Protocol and provenance

The evaluation replayed 390 policy blocks and 20,400 policy episodes over 380 frozen expert-admitted scenarios. All 15 PolicyNet runs used matched D3 exposure, initialization and optimization budgets. The Phase-1 boundary was $|L| = 3,624$ and the final update was $U = 10,872$. The 4-way N=10 lot was evaluated at U. Each policy used CPU FP32 PyTorch eval mode with gradients disabled, one Torch thread per worker, D3 normalization and observation index 3 masked after normalization. DART noise, training updates, re-admission, exclusions and changes to scenario order were all zero.

Execution commit `95b858b87ab674010b8a60393336d06eb03cde6b`. Preregistration commit `7e7ff59cfa0083ab3562b681182372a1b15ae91d` and SHA-256 `752713d3da0022868e9bfbb4bd7d5cafc49a875d02ca8b1624f385f0b73114a4`. The evaluation took 2252.1 seconds through matrix validation with 12 workers, including 2139.2 seconds for rollout execution. The [machine-readable results](summary.json) include every ordered episode, per-seed block and aggregate.

## Pooled physical success

Each cell pools successful episodes over the five training seeds. The 3+4+5-way rows also pool the three topologies at the given fleet size. The denominator includes every policy episode, including episodes with an admissibility violation. The 4-way N=10 scenarios are held out at the fleet-size level.

| Topology | N | Checkpoint | Mode | Curriculum | Uniform | Anti |
| --- | --- | --- | --- | --- | --- | --- |
| 3-way | 2 | \|L\| | passthrough | 36/250 | 249/250 | 250/250 |
| 3-way | 2 | \|L\| | aegis_z1_follow | 29/250 | 250/250 | 250/250 |
| 3-way | 2 | U | passthrough | 249/250 | 248/250 | 250/250 |
| 3-way | 2 | U | aegis_z1_follow | 250/250 | 250/250 | 250/250 |
| 3-way | 5 | \|L\| | passthrough | 0/250 | 221/250 | 198/250 |
| 3-way | 5 | \|L\| | aegis_z1_follow | 0/250 | 250/250 | 250/250 |
| 3-way | 5 | U | passthrough | 229/250 | 230/250 | 233/250 |
| 3-way | 5 | U | aegis_z1_follow | 250/250 | 249/250 | 250/250 |
| 4-way | 2 | \|L\| | passthrough | 16/250 | 249/250 | 249/250 |
| 4-way | 2 | \|L\| | aegis_z1_follow | 15/250 | 250/250 | 250/250 |
| 4-way | 2 | U | passthrough | 247/250 | 248/250 | 249/250 |
| 4-way | 2 | U | aegis_z1_follow | 250/250 | 250/250 | 250/250 |
| 4-way | 5 | \|L\| | passthrough | 0/250 | 230/250 | 207/250 |
| 4-way | 5 | \|L\| | aegis_z1_follow | 0/250 | 249/250 | 249/250 |
| 4-way | 5 | U | passthrough | 231/250 | 234/250 | 225/250 |
| 4-way | 5 | U | aegis_z1_follow | 250/250 | 250/250 | 250/250 |
| 5-way | 2 | \|L\| | passthrough | 243/250 | 243/250 | 193/250 |
| 5-way | 2 | \|L\| | aegis_z1_follow | 250/250 | 250/250 | 249/250 |
| 5-way | 2 | U | passthrough | 247/250 | 248/250 | 245/250 |
| 5-way | 2 | U | aegis_z1_follow | 250/250 | 250/250 | 250/250 |
| 5-way | 5 | \|L\| | passthrough | 201/250 | 222/250 | 104/250 |
| 5-way | 5 | \|L\| | aegis_z1_follow | 247/250 | 248/250 | 226/250 |
| 5-way | 5 | U | passthrough | 223/250 | 234/250 | 227/250 |
| 5-way | 5 | U | aegis_z1_follow | 250/250 | 250/250 | 250/250 |
| 4-way | 10 | U | passthrough | 211/400 | 200/400 | 192/400 |
| 4-way | 10 | U | aegis_z1_follow | 373/400 | 370/400 | 379/400 |
| 3+4+5-way | 2 | \|L\| | passthrough | 295/750 | 741/750 | 692/750 |
| 3+4+5-way | 2 | \|L\| | aegis_z1_follow | 294/750 | 750/750 | 749/750 |
| 3+4+5-way | 2 | U | passthrough | 743/750 | 744/750 | 744/750 |
| 3+4+5-way | 2 | U | aegis_z1_follow | 750/750 | 750/750 | 750/750 |
| 3+4+5-way | 5 | \|L\| | passthrough | 201/750 | 673/750 | 509/750 |
| 3+4+5-way | 5 | \|L\| | aegis_z1_follow | 247/750 | 747/750 | 725/750 |
| 3+4+5-way | 5 | U | passthrough | 683/750 | 698/750 | 685/750 |
| 3+4+5-way | 5 | U | aegis_z1_follow | 750/750 | 749/750 | 750/750 |

[Physical success figure (PNG)](physical_success.png) · [PDF](physical_success.pdf)

## RQ1-topo primary contrasts

For each training seed, the paired delta is the physical-success difference in percentage points on the same scenarios. The mean is over seeds 0–4. The 95% intervals are the linear 2.5th and 97.5th percentiles of 10,000 paired seed-bootstrap means drawn with NumPy generator seed 0. The joint rule requires all eight lower bounds to exceed zero. Each checkpoint rule requires all four lower bounds for that checkpoint to exceed zero.

| Scope | N | Checkpoint | Mode | Contrast | Mean (pp) | 95% interval (pp) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5-way | 5 | \|L\| | passthrough | Curriculum − Uniform | -8.40 | [-14.40, -1.60] | Curriculum disadvantage |
| 5-way | 5 | \|L\| | passthrough | Curriculum − Anti | +38.80 | [+27.20, +50.80] | Curriculum advantage |
| 5-way | 5 | U | passthrough | Curriculum − Uniform | -4.40 | [-6.80, -1.20] | Curriculum disadvantage |
| 5-way | 5 | U | passthrough | Curriculum − Anti | -1.60 | [-4.00, +2.40] | Inconclusive |
| 3+4+5-way | 5 | \|L\| | passthrough | Curriculum − Uniform | -62.93 | [-66.53, -59.07] | Curriculum disadvantage |
| 3+4+5-way | 5 | \|L\| | passthrough | Curriculum − Anti | -41.07 | [-52.27, -27.33] | Curriculum disadvantage |
| 3+4+5-way | 5 | U | passthrough | Curriculum − Uniform | -2.00 | [-3.60, -0.13] | Curriculum disadvantage |
| 3+4+5-way | 5 | U | passthrough | Curriculum − Anti | -0.27 | [-3.20, +2.53] | Inconclusive |

The results **did not meet** the joint positive RQ1-topo criterion. They **did not meet** the positive criterion at $|L|$ and **did not meet** it at U.

[Primary contrast figure (PNG)](primary_contrasts.png) · [PDF](primary_contrasts.pdf)

## Secondary contrasts

Among the 60 secondary contrasts, 2 show a Curriculum advantage, 22 show a Curriculum disadvantage and 36 are inconclusive under the preregistered interval rule. The machine-readable results contain all secondary contrasts and their per-seed deltas.

Up to eight secondary contrasts with a directional interval are shown below, ordered by absolute mean delta.

| Scope | N | Checkpoint | Mode | Contrast | Mean (pp) | 95% interval (pp) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3-way | 5 | \|L\| | aegis_z1_follow | Curriculum − Uniform | -100.00 | [-100.00, -100.00] | Curriculum disadvantage |
| 3-way | 5 | \|L\| | aegis_z1_follow | Curriculum − Anti | -100.00 | [-100.00, -100.00] | Curriculum disadvantage |
| 4-way | 5 | \|L\| | aegis_z1_follow | Curriculum − Uniform | -99.60 | [-100.00, -98.80] | Curriculum disadvantage |
| 4-way | 5 | \|L\| | aegis_z1_follow | Curriculum − Anti | -99.60 | [-100.00, -98.80] | Curriculum disadvantage |
| 4-way | 2 | \|L\| | aegis_z1_follow | Curriculum − Uniform | -94.00 | [-95.60, -92.40] | Curriculum disadvantage |
| 4-way | 2 | \|L\| | aegis_z1_follow | Curriculum − Anti | -94.00 | [-95.60, -92.40] | Curriculum disadvantage |
| 4-way | 2 | \|L\| | passthrough | Curriculum − Uniform | -93.20 | [-95.60, -90.40] | Curriculum disadvantage |
| 4-way | 2 | \|L\| | passthrough | Curriculum − Anti | -93.20 | [-94.80, -91.60] | Curriculum disadvantage |

## Matched-seed historical comparison

Final E1-topo results at U are paired by training seed and scenario with frozen E1-v2 results at update 3,603. The table shows pooled current and frozen success counts with their difference in percentage points. The 4-way N=2 shielded Uniform comparison uses the frozen E3 BC reference of 247/250. Historical reruns were zero.

| Topology | N | Mode | Curriculum | Uniform | Anti |
| --- | --- | --- | --- | --- | --- |
| 3-way | 2 | passthrough | 249/250 vs 242/250 (+2.8 pp) | 248/250 vs 240/250 (+3.2 pp) | 250/250 vs 247/250 (+1.2 pp) |
| 3-way | 2 | aegis_z1_follow | 250/250 vs 247/250 (+1.2 pp) | 250/250 vs 248/250 (+0.8 pp) | 250/250 vs 249/250 (+0.4 pp) |
| 3-way | 5 | passthrough | 229/250 vs 199/250 (+12.0 pp) | 230/250 vs 212/250 (+7.2 pp) | 233/250 vs 214/250 (+7.6 pp) |
| 3-way | 5 | aegis_z1_follow | 250/250 vs 248/250 (+0.8 pp) | 249/250 vs 248/250 (+0.4 pp) | 250/250 vs 247/250 (+1.2 pp) |
| 4-way | 2 | passthrough | 247/250 vs 244/250 (+1.2 pp) | 248/250 vs 247/250 (+0.4 pp) | 249/250 vs 247/250 (+0.8 pp) |
| 4-way | 2 | aegis_z1_follow | N/A — no frozen reference | 250/250 vs 247/250 (+1.2 pp) | N/A — no frozen reference |
| 4-way | 5 | passthrough | 231/250 vs 210/250 (+8.4 pp) | 234/250 vs 220/250 (+5.6 pp) | 225/250 vs 213/250 (+4.8 pp) |
| 4-way | 5 | aegis_z1_follow | 250/250 vs 248/250 (+0.8 pp) | 250/250 vs 247/250 (+1.2 pp) | 250/250 vs 248/250 (+0.8 pp) |
| 5-way | 2 | passthrough | 247/250 vs 193/250 (+21.6 pp) | 248/250 vs 199/250 (+19.6 pp) | 245/250 vs 198/250 (+18.8 pp) |
| 5-way | 2 | aegis_z1_follow | 250/250 vs 237/250 (+5.2 pp) | 250/250 vs 237/250 (+5.2 pp) | 250/250 vs 236/250 (+5.6 pp) |
| 5-way | 5 | passthrough | 223/250 vs 88/250 (+54.0 pp) | 234/250 vs 102/250 (+52.8 pp) | 227/250 vs 95/250 (+52.8 pp) |
| 5-way | 5 | aegis_z1_follow | 250/250 vs 185/250 (+26.0 pp) | 250/250 vs 206/250 (+17.6 pp) | 250/250 vs 211/250 (+15.6 pp) |
| 4-way | 10 | passthrough | 211/400 vs 85/400 (+31.5 pp) | 200/400 vs 117/400 (+20.8 pp) | 192/400 vs 96/400 (+24.0 pp) |
| 4-way | 10 | aegis_z1_follow | 373/400 vs 351/400 (+5.5 pp) | 370/400 vs 354/400 (+4.0 pp) | 379/400 vs 339/400 (+10.0 pp) |

### Descriptive engineering checks

The six criteria apply to final Curriculum with `aegis_z1_follow`. Simultaneous first contact counts in both applicable engineering categories. These criteria describe engineering performance. G9 assesses methodological integrity.

| Measurement | Criterion | E1-topo | Frozen E1-v2 | Result |
| --- | --- | --- | --- | --- |
| 4-way N=5 physical success | >= 236/250 | 250/250 | 248/250 | Met |
| 4-way N=10 physical success | >= 331/400 | 373/400 | 351/400 | Met |
| 5-way N=5 physical success, positive gain | >= 186/250 | 250/250 | 185/250 | Met |
| 5-way N=5 physical success, recovery | >= 223/250 | 250/250 | 185/250 | Met |
| 5-way N=5 wall or simultaneous first contact | <= 5/250 | 0/250 | 8/250 | Met |
| 5-way N=5 robot-robot or simultaneous first contact | <= 5/250 | 0/250 | 47/250 | Met |

## Pooled outcome and intervention metrics

Episode rates use the full cell denominator. A veto episode has at least one post-start veto. The veto tick rate uses post-start active agent ticks. First-contact categories are exclusive here. The completion-time ratio is the mean of policy time divided by frozen expert time over paired physical successes. A dash denotes zero eligible pairs.

| Topology | N | Checkpoint | Mode | Regime | Admission violation | Successful and admissible | Deadlock | Timeout | Wall | Robot-robot | Simultaneous | Veto per tick | Veto per episode | Time ratio | Pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-way | 2 | \|L\| | passthrough | Curriculum | 0.0% | 14.4% | 80.0% | 0.0% | 4.0% | 2.4% | 0.0% | 0.00% | 0.0% | 1.207 | 36 |
| 3-way | 2 | \|L\| | passthrough | Uniform | 6.4% | 93.2% | 0.0% | 0.0% | 0.4% | 0.0% | 0.0% | 0.00% | 0.0% | 0.987 | 249 |
| 3-way | 2 | \|L\| | passthrough | Anti | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00% | 0.0% | 0.997 | 250 |
| 3-way | 2 | \|L\| | aegis_z1_follow | Curriculum | 0.0% | 11.6% | 86.8% | 0.0% | 3.6% | 0.0% | 0.0% | 3.10% | 36.4% | 1.240 | 29 |
| 3-way | 2 | \|L\| | aegis_z1_follow | Uniform | 6.4% | 93.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.62% | 49.6% | 1.003 | 250 |
| 3-way | 2 | \|L\| | aegis_z1_follow | Anti | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.28% | 49.6% | 1.007 | 250 |
| 3-way | 2 | U | passthrough | Curriculum | 4.4% | 95.2% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00% | 0.0% | 0.993 | 249 |
| 3-way | 2 | U | passthrough | Uniform | 5.2% | 94.0% | 0.0% | 0.0% | 0.4% | 0.4% | 0.0% | 0.00% | 0.0% | 0.989 | 248 |
| 3-way | 2 | U | passthrough | Anti | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00% | 0.0% | 0.988 | 250 |
| 3-way | 2 | U | aegis_z1_follow | Curriculum | 4.4% | 95.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.21% | 46.0% | 1.007 | 250 |
| 3-way | 2 | U | aegis_z1_follow | Uniform | 5.2% | 94.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.31% | 47.6% | 1.006 | 250 |
| 3-way | 2 | U | aegis_z1_follow | Anti | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.25% | 47.6% | 1.005 | 250 |
| 3-way | 5 | \|L\| | passthrough | Curriculum | 3.6% | 0.0% | 98.4% | 0.8% | 4.4% | 19.6% | 0.0% | 0.00% | 0.0% | — | 0 |
| 3-way | 5 | \|L\| | passthrough | Uniform | 22.8% | 67.6% | 2.0% | 0.0% | 2.4% | 8.8% | 0.0% | 0.00% | 0.0% | 0.945 | 221 |
| 3-way | 5 | \|L\| | passthrough | Anti | 21.2% | 60.8% | 0.4% | 0.0% | 0.4% | 20.4% | 0.0% | 0.00% | 0.0% | 0.983 | 198 |
| 3-way | 5 | \|L\| | aegis_z1_follow | Curriculum | 4.0% | 0.0% | 100.0% | 0.0% | 2.0% | 0.0% | 0.0% | 5.44% | 75.2% | — | 0 |
| 3-way | 5 | \|L\| | aegis_z1_follow | Uniform | 26.4% | 73.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.83% | 100.0% | 1.006 | 250 |
| 3-way | 5 | \|L\| | aegis_z1_follow | Anti | 27.6% | 72.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 4.14% | 100.0% | 1.013 | 250 |
| 3-way | 5 | U | passthrough | Curriculum | 24.0% | 68.0% | 1.2% | 0.0% | 0.4% | 8.0% | 0.0% | 0.00% | 0.0% | 0.974 | 229 |
| 3-way | 5 | U | passthrough | Uniform | 24.4% | 69.2% | 2.4% | 0.0% | 0.4% | 7.2% | 0.4% | 0.00% | 0.0% | 0.961 | 230 |
| 3-way | 5 | U | passthrough | Anti | 19.2% | 74.0% | 0.8% | 0.0% | 0.8% | 6.0% | 0.0% | 0.00% | 0.0% | 0.964 | 233 |
| 3-way | 5 | U | aegis_z1_follow | Curriculum | 25.2% | 74.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.29% | 100.0% | 1.011 | 250 |
| 3-way | 5 | U | aegis_z1_follow | Uniform | 28.8% | 70.8% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 2.30% | 100.0% | 1.009 | 249 |
| 3-way | 5 | U | aegis_z1_follow | Anti | 24.0% | 76.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.41% | 100.0% | 1.009 | 250 |
| 4-way | 2 | \|L\| | passthrough | Curriculum | 0.0% | 6.4% | 87.6% | 1.2% | 2.4% | 2.8% | 0.0% | 0.00% | 0.0% | 1.303 | 16 |
| 4-way | 2 | \|L\| | passthrough | Uniform | 8.0% | 91.6% | 0.0% | 0.0% | 0.0% | 0.4% | 0.0% | 0.00% | 0.0% | 0.988 | 249 |
| 4-way | 2 | \|L\| | passthrough | Anti | 8.8% | 90.8% | 0.0% | 0.0% | 0.0% | 0.4% | 0.0% | 0.00% | 0.0% | 0.989 | 249 |
| 4-way | 2 | \|L\| | aegis_z1_follow | Curriculum | 0.0% | 6.0% | 92.8% | 0.8% | 1.2% | 0.0% | 0.0% | 2.04% | 24.0% | 1.300 | 15 |
| 4-way | 2 | \|L\| | aegis_z1_follow | Uniform | 8.0% | 92.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.27% | 43.6% | 1.006 | 250 |
| 4-way | 2 | \|L\| | aegis_z1_follow | Anti | 8.8% | 91.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.15% | 42.8% | 1.004 | 250 |
| 4-way | 2 | U | passthrough | Curriculum | 8.4% | 90.4% | 0.0% | 0.0% | 0.0% | 1.2% | 0.0% | 0.00% | 0.0% | 0.998 | 247 |
| 4-way | 2 | U | passthrough | Uniform | 9.2% | 90.0% | 0.0% | 0.0% | 0.0% | 0.8% | 0.0% | 0.00% | 0.0% | 0.996 | 248 |
| 4-way | 2 | U | passthrough | Anti | 6.0% | 93.6% | 0.0% | 0.0% | 0.0% | 0.4% | 0.0% | 0.00% | 0.0% | 0.998 | 249 |
| 4-way | 2 | U | aegis_z1_follow | Curriculum | 8.4% | 91.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.03% | 40.4% | 1.010 | 250 |
| 4-way | 2 | U | aegis_z1_follow | Uniform | 9.2% | 90.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.98% | 40.0% | 1.008 | 250 |
| 4-way | 2 | U | aegis_z1_follow | Anti | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.99% | 41.6% | 1.008 | 250 |
| 4-way | 5 | \|L\| | passthrough | Curriculum | 0.0% | 0.0% | 99.2% | 0.8% | 1.6% | 18.8% | 0.0% | 0.00% | 0.0% | — | 0 |
| 4-way | 5 | \|L\| | passthrough | Uniform | 22.8% | 69.6% | 0.4% | 0.0% | 0.8% | 7.2% | 0.0% | 0.00% | 0.0% | 0.949 | 230 |
| 4-way | 5 | \|L\| | passthrough | Anti | 16.8% | 66.8% | 2.4% | 0.0% | 1.2% | 16.0% | 0.0% | 0.00% | 0.0% | 0.964 | 207 |
| 4-way | 5 | \|L\| | aegis_z1_follow | Curriculum | 0.4% | 0.0% | 100.0% | 0.0% | 0.8% | 0.0% | 0.0% | 5.56% | 70.8% | — | 0 |
| 4-way | 5 | \|L\| | aegis_z1_follow | Uniform | 26.4% | 73.2% | 0.4% | 0.0% | 0.4% | 0.0% | 0.0% | 2.68% | 100.0% | 1.011 | 249 |
| 4-way | 5 | \|L\| | aegis_z1_follow | Anti | 26.4% | 73.2% | 0.4% | 0.0% | 0.4% | 0.0% | 0.0% | 3.90% | 99.6% | 1.007 | 249 |
| 4-way | 5 | U | passthrough | Curriculum | 16.0% | 77.6% | 0.8% | 0.0% | 0.0% | 7.6% | 0.0% | 0.00% | 0.0% | 0.971 | 231 |
| 4-way | 5 | U | passthrough | Uniform | 14.8% | 79.2% | 0.4% | 0.0% | 0.0% | 6.4% | 0.0% | 0.00% | 0.0% | 0.971 | 234 |
| 4-way | 5 | U | passthrough | Anti | 18.0% | 73.2% | 1.6% | 0.0% | 0.4% | 9.6% | 0.0% | 0.00% | 0.0% | 0.963 | 225 |
| 4-way | 5 | U | aegis_z1_follow | Curriculum | 21.6% | 78.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.22% | 100.0% | 1.015 | 250 |
| 4-way | 5 | U | aegis_z1_follow | Uniform | 22.0% | 78.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.20% | 100.0% | 1.013 | 250 |
| 4-way | 5 | U | aegis_z1_follow | Anti | 21.6% | 78.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.30% | 100.0% | 1.013 | 250 |
| 5-way | 2 | \|L\| | passthrough | Curriculum | 0.0% | 97.2% | 0.0% | 0.0% | 1.6% | 1.2% | 0.0% | 0.00% | 0.0% | 0.982 | 243 |
| 5-way | 2 | \|L\| | passthrough | Uniform | 0.0% | 97.2% | 0.0% | 0.0% | 1.2% | 1.6% | 0.0% | 0.00% | 0.0% | 0.978 | 243 |
| 5-way | 2 | \|L\| | passthrough | Anti | 0.0% | 77.2% | 0.0% | 0.0% | 9.6% | 13.2% | 0.0% | 0.00% | 0.0% | 0.658 | 193 |
| 5-way | 2 | \|L\| | aegis_z1_follow | Curriculum | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.93% | 39.6% | 1.005 | 250 |
| 5-way | 2 | \|L\| | aegis_z1_follow | Uniform | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.72% | 40.8% | 1.002 | 250 |
| 5-way | 2 | \|L\| | aegis_z1_follow | Anti | 0.0% | 99.6% | 0.4% | 0.0% | 0.4% | 0.0% | 0.0% | 19.63% | 100.0% | 0.883 | 249 |
| 5-way | 2 | U | passthrough | Curriculum | 0.0% | 98.8% | 0.0% | 0.0% | 0.4% | 0.8% | 0.0% | 0.00% | 0.0% | 0.996 | 247 |
| 5-way | 2 | U | passthrough | Uniform | 0.0% | 99.2% | 0.0% | 0.0% | 0.8% | 0.0% | 0.0% | 0.00% | 0.0% | 1.001 | 248 |
| 5-way | 2 | U | passthrough | Anti | 0.0% | 98.0% | 0.0% | 0.0% | 1.2% | 0.8% | 0.0% | 0.00% | 0.0% | 0.999 | 245 |
| 5-way | 2 | U | aegis_z1_follow | Curriculum | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.74% | 34.4% | 1.004 | 250 |
| 5-way | 2 | U | aegis_z1_follow | Uniform | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.59% | 31.2% | 1.004 | 250 |
| 5-way | 2 | U | aegis_z1_follow | Anti | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.78% | 34.0% | 1.004 | 250 |
| 5-way | 5 | \|L\| | passthrough | Curriculum | 21.2% | 60.0% | 7.2% | 0.0% | 4.0% | 15.6% | 0.0% | 0.00% | 0.0% | 0.862 | 201 |
| 5-way | 5 | \|L\| | passthrough | Uniform | 16.4% | 72.8% | 1.2% | 0.0% | 2.8% | 8.4% | 0.0% | 0.00% | 0.0% | 0.914 | 222 |
| 5-way | 5 | \|L\| | passthrough | Anti | 18.8% | 30.8% | 2.4% | 0.0% | 22.8% | 35.6% | 0.0% | 0.00% | 0.0% | 0.498 | 104 |
| 5-way | 5 | \|L\| | aegis_z1_follow | Curriculum | 3.6% | 95.2% | 1.2% | 0.0% | 1.2% | 0.0% | 0.0% | 2.54% | 100.0% | 1.008 | 247 |
| 5-way | 5 | \|L\| | aegis_z1_follow | Uniform | 5.6% | 93.6% | 0.8% | 0.0% | 0.4% | 0.0% | 0.0% | 2.94% | 100.0% | 1.006 | 248 |
| 5-way | 5 | \|L\| | aegis_z1_follow | Anti | 7.2% | 83.6% | 9.6% | 0.0% | 6.0% | 3.6% | 0.0% | 35.28% | 100.0% | 0.862 | 226 |
| 5-way | 5 | U | passthrough | Curriculum | 10.8% | 78.8% | 1.2% | 0.0% | 0.0% | 10.8% | 0.0% | 0.00% | 0.0% | 0.952 | 223 |
| 5-way | 5 | U | passthrough | Uniform | 11.6% | 82.0% | 0.8% | 0.0% | 0.4% | 6.0% | 0.0% | 0.00% | 0.0% | 0.964 | 234 |
| 5-way | 5 | U | passthrough | Anti | 11.6% | 80.0% | 0.4% | 0.0% | 1.2% | 8.0% | 0.0% | 0.00% | 0.0% | 0.962 | 227 |
| 5-way | 5 | U | aegis_z1_follow | Curriculum | 6.4% | 93.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.65% | 99.6% | 1.008 | 250 |
| 5-way | 5 | U | aegis_z1_follow | Uniform | 6.0% | 94.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.47% | 100.0% | 1.008 | 250 |
| 5-way | 5 | U | aegis_z1_follow | Anti | 6.4% | 93.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.68% | 98.0% | 1.009 | 250 |
| 4-way | 10 | U | passthrough | Curriculum | 34.5% | 29.5% | 16.0% | 0.0% | 2.5% | 44.5% | 0.0% | 0.00% | 0.0% | 0.929 | 211 |
| 4-way | 10 | U | passthrough | Uniform | 34.0% | 29.2% | 15.5% | 0.0% | 1.8% | 48.0% | 0.0% | 0.00% | 0.0% | 0.926 | 200 |
| 4-way | 10 | U | passthrough | Anti | 34.8% | 25.5% | 15.2% | 0.0% | 1.0% | 50.5% | 0.0% | 0.00% | 0.0% | 0.934 | 192 |
| 4-way | 10 | U | aegis_z1_follow | Curriculum | 27.3% | 69.0% | 4.2% | 0.0% | 2.2% | 1.0% | 0.0% | 6.30% | 100.0% | 1.019 | 373 |
| 4-way | 10 | U | aegis_z1_follow | Uniform | 31.2% | 65.0% | 6.5% | 0.2% | 1.0% | 1.5% | 0.0% | 6.11% | 100.0% | 1.018 | 370 |
| 4-way | 10 | U | aegis_z1_follow | Anti | 29.8% | 67.8% | 4.2% | 0.0% | 1.0% | 0.8% | 0.0% | 5.85% | 100.0% | 1.017 | 379 |

## 5-way short-deadline diagnostics

Snapshots use the same trajectories at 48 and 75 seconds for N=2 and N=5. The primary metrics use 60 and 105 seconds.

| N | Checkpoint | Mode | Regime | Deadline (s) | Physical success | Collision | Deadlock | Timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | \|L\| | passthrough | Curriculum | 48 | 97.2% | 2.8% | 0.0% | 0.0% |
| 2 | \|L\| | passthrough | Uniform | 48 | 97.2% | 2.8% | 0.0% | 0.0% |
| 2 | \|L\| | passthrough | Anti | 48 | 77.2% | 22.8% | 0.0% | 0.0% |
| 2 | \|L\| | aegis_z1_follow | Curriculum | 48 | 100.0% | 0.0% | 0.0% | 0.0% |
| 2 | \|L\| | aegis_z1_follow | Uniform | 48 | 100.0% | 0.0% | 0.0% | 0.0% |
| 2 | \|L\| | aegis_z1_follow | Anti | 48 | 99.6% | 0.4% | 0.4% | 0.0% |
| 2 | U | passthrough | Curriculum | 48 | 98.8% | 1.2% | 0.0% | 0.0% |
| 2 | U | passthrough | Uniform | 48 | 99.2% | 0.8% | 0.0% | 0.0% |
| 2 | U | passthrough | Anti | 48 | 98.0% | 2.0% | 0.0% | 0.0% |
| 2 | U | aegis_z1_follow | Curriculum | 48 | 100.0% | 0.0% | 0.0% | 0.0% |
| 2 | U | aegis_z1_follow | Uniform | 48 | 100.0% | 0.0% | 0.0% | 0.0% |
| 2 | U | aegis_z1_follow | Anti | 48 | 100.0% | 0.0% | 0.0% | 0.0% |
| 5 | \|L\| | passthrough | Curriculum | 75 | 76.8% | 19.6% | 7.2% | 3.6% |
| 5 | \|L\| | passthrough | Uniform | 75 | 72.0% | 11.2% | 1.2% | 16.8% |
| 5 | \|L\| | passthrough | Anti | 75 | 41.6% | 58.4% | 2.4% | 0.0% |
| 5 | \|L\| | aegis_z1_follow | Curriculum | 75 | 55.2% | 1.2% | 1.2% | 43.6% |
| 5 | \|L\| | aegis_z1_follow | Uniform | 75 | 58.0% | 0.4% | 0.8% | 41.2% |
| 5 | \|L\| | aegis_z1_follow | Anti | 75 | 90.4% | 9.6% | 9.6% | 0.0% |
| 5 | U | passthrough | Curriculum | 75 | 65.6% | 10.8% | 1.2% | 23.6% |
| 5 | U | passthrough | Uniform | 75 | 64.4% | 6.4% | 0.8% | 29.2% |
| 5 | U | passthrough | Anti | 75 | 65.2% | 9.2% | 0.4% | 25.6% |
| 5 | U | aegis_z1_follow | Curriculum | 75 | 58.0% | 0.0% | 0.0% | 42.0% |
| 5 | U | aegis_z1_follow | Uniform | 75 | 58.0% | 0.0% | 0.0% | 42.0% |
| 5 | U | aegis_z1_follow | Anti | 75 | 58.0% | 0.0% | 0.0% | 42.0% |

## Admission and rejection

The frozen expert references cover each of the 380 scenarios. The admission counts below describe the construction of the frozen lots. The 4-way scenario lists provide the admitted IDs. Policy-side admission violations are reported above and in the per-seed results.

| Topology | N | Admitted | Expert candidates rejected |
| --- | --- | --- | --- |
| 3-way | 2 | 50 | 0 |
| 3-way | 5 | 50 | 3 |
| 4-way | 2 | 50 | Unavailable in frozen lot |
| 4-way | 5 | 50 | Unavailable in frozen lot |
| 5-way | 2 | 50 | 1 |
| 5-way | 5 | 50 | 31 |
| 4-way | 10 | 80 | Unavailable in frozen lot |

D3 retained 1,947 of 2,057 candidates. Nominal admission rejection uses all candidates. DART rejection is conditional on replay. Total rejection includes every candidate that did not enter D3.

| Topology | N | Candidates | Accepted | DART replays | Nominal rejection | DART rejection | Total rejection | Historical nominal ceiling exceeded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-way | 1 | 351 | 350 | 351 | 0.0% | 0.3% | 0.3% | — |
| 3-way | 2 | 122 | 120 | 122 | 0.0% | 1.6% | 1.6% | No |
| 3-way | 3 | 89 | 84 | 87 | 2.2% | 3.4% | 5.6% | — |
| 3-way | 4 | 59 | 49 | 58 | 1.7% | 15.5% | 16.9% | — |
| 3-way | 5 | 62 | 46 | 58 | 6.5% | 20.7% | 25.8% | No |
| 4-way | 1 | 350 | 350 | 350 | 0.0% | 0.0% | 0.0% | — |
| 4-way | 2 | 121 | 120 | 121 | 0.0% | 0.8% | 0.8% | — |
| 4-way | 3 | 91 | 84 | 89 | 2.2% | 5.6% | 7.7% | — |
| 4-way | 4 | 55 | 49 | 53 | 3.6% | 7.5% | 10.9% | — |
| 4-way | 5 | 56 | 46 | 50 | 10.7% | 8.0% | 17.9% | — |
| 5-way | 1 | 350 | 350 | 350 | 0.0% | 0.0% | 0.0% | — |
| 5-way | 2 | 122 | 120 | 121 | 0.8% | 0.8% | 1.6% | No |
| 5-way | 3 | 95 | 84 | 85 | 10.5% | 1.2% | 11.6% | — |
| 5-way | 4 | 59 | 49 | 49 | 16.9% | 0.0% | 16.9% | — |
| 5-way | 5 | 75 | 46 | 48 | 36.0% | 4.2% | 38.7% | No |

## Preregistered limitations

The five paired training seeds provide limited inferential resolution. Bootstrap intervals condition on the fixed expert-admitted scenarios and do not capture the full uncertainty from scenario sampling, admission, dataset collection or topology selection. Ten thousand bootstrap replicates improve numerical stability without increasing the number of independent training seeds.

D3 contains all three evaluated topologies. The experiment assesses generalization to unseen scenarios within those topologies. It cannot establish zero-shot transfer to an unseen topology.

The 3-way and 4-way evaluations use primary deadlines of 48 and 75 seconds for two and five agents. The 5-way evaluation uses 60 and 105 seconds. Geometry, maneuver distributions, deadline budgets and admission probabilities differ across topologies.

Successful DART collection conditions the training distribution on recoverable expert trajectories. Admission and rejection statistics must accompany all performance claims.

The historical E1-v2 comparison changes training data, normalization and potentially optimization budget. It is a descriptive comparison of training pipelines. The matched E1-topo triplets isolate the effect of Phase-1 topology ordering under the specified schedule.
