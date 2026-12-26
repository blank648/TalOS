# E0 — Expert Evaluation and Gate G-EXP

On commit `S1-10`, evaluation and DoD verification are executed from `TalOS/thesis/`.

```sh
uv run python -m experiments.e0_expert.run
uv run python tools/dod.py S1-10
```

Evaluation can also be launched with `uv run python experiments/e0_expert/run.py`.
The optional `--workers` argument changes process count without altering seeds.

## Method

The nominal expert runs through the simulator's `run_admitted_episode`. Each fleet
size has 200 admitted episodes organized in eight blocks of 25. Fleets with
`N = 1, 2, 3, 5` use split `test`, starting at indices `0`, `25,600`, `51,200`,
and `76,800`. The `N = 10` fleet uses split `heldout_n10`, starting at index `0`.
Blocks are spaced `3,200` indices apart, sufficient for the `128` attempts allowed
per episode. Within each block, the cursor advances by `rejections + 1` after each
admitted episode.

Success and deadlock are episode-level properties. An episode counts toward
collisions or timeout if at least one agent enters that state. Those fractions
use the `200` admitted episodes as denominator. The rejection rate is computed as
`total_rejections / (episodes + total_rejections)`.

The results file records the base commit of the run and the seed ranges actually
consumed per block. `first_seed` is the first attempted seed, and `last_seed` is
the last admitted seed. [JSON results](../../results/e0_expert/summary.json)

## Results

| N | Admitted episodes | Success | Collisions | Timeout | Deadlock | Rejected / attempts | Rejection rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 100% | 0% | 0% | 0% | 0 / 200 | 0% |
| 2 | 200 | 100% | 0% | 0% | 0% | 0 / 200 | 0% |
| 3 | 200 | 100% | 0% | 0% | 0% | 3 / 203 | 1.4778% |
| 5 | 200 | 100% | 0% | 0% | 0% | 22 / 222 | 9.9099% |
| 10 | 200 | 100% | 0% | 0% | 0% | 254 / 454 | 55.9471% |

For `N ≤ 5`, rejections remain below the `20%` threshold, peaking at `9.9099%`
at `N = 5`. Fleets with `N = 2, 3`, and `5` pass all success, collision, and
timeout thresholds.

At `N = 10`, `454` attempts for `200` admitted scenes correspond to `2.27`
attempts per admitted episode. The `55.9471%` rejection rate reflects the scene
admissibility boundary for `E1/E2`. All `200` admitted episodes succeeded; for
`N = 10`, `G-EXP` requires reporting the observed counts.
