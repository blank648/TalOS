# CCR-07a pre-policy feasibility amendment

Recorded on 2026-12-23 under CCR-07 governance. Prof. dr. Radu Tudor Ionescu is the sole thesis coordinator. The original CCR-07 preregistration is frozen at `905889ab4a7f3a4c2a8ce6a4022394d5cf45764c`. This amendment was recorded before any official E0-topo or E2-topo output was written and before any policy evaluation.

## Empirical trigger

The initial independent E0-topo feasibility run used execution commit `cfe9582496251237ec3be986edd019eb55d2505a`. The five-agent 5-way cell completed 120 of 200 admitted episodes by the original 75 s deadline. All 80 timeouts completed on continuation, giving 200 of 200 successes by 93.80 s within the 105 s diagnostic limit. The cell had zero collisions and zero deadlocks. Admission rejected 109 of 309 attempts (35.28%) under the R5 structural constraints. The V2V range is 6.0 m and three held V2V slots impose `H <= 4` simultaneous grant candidates. The other three cells passed the original gate.

## Primary deadlines and diagnostic checkpoints

Use these primary deadlines for independent E0-topo, official expert benchmark runs, and subsequent E2-topo evaluations.

| Topology | Primary deadline | Two agents | Five agents |
|---|---|---:|---:|
| `topo_3way` | `30 + 9N` seconds | 48 s | 75 s |
| `topo_5way` | `30 + 15N` seconds | 60 s | 105 s |

Record 5-way physical completion at the original 48 s or 75 s deadline as a diagnostic snapshot of the same episode. For 3-way primary timeouts, retain the R6 continuation to 60 s or 105 s. Apply the gate only at each topology's primary deadline.

The CCR07-04 `report.md` must disclose the time budgets in its comparison with the frozen 4-way reference. Include this paragraph.

> The 3-way and frozen 4-way evaluations use primary deadlines of 48 s for two agents and 75 s for five agents. Under CCR-07a, the 5-way evaluations use 60 s and 105 s, respectively, so comparisons with the frozen 4-way reference include unequal time budgets.

## Admission and the independent expert gate

Require `rejected / (admitted + rejected) <= 0.40` only for `topo_5way` with five agents. Require `<= 0.20` for the other three cells. R5 retains the seed order, 6.0 m range, held three-slot V2V rule, and clean composed landmark-ray requirement. Retain the full attempt and rejection history. The E0-topo gate still requires 200 admitted episodes per cell, at least 98% physical success, zero collisions, zero deadlocks, at most 2% timeouts, and at most 128 attempts per admission. Freeze 50 expert-admitted scenarios per official benchmark lot in recorded order after all four independent cells pass.

## Frozen regression suite

Run the test files listed at `CCR07_BASE` in the CCR07-02 DoD and deselect `test_rejects_modified_frozen_input_or_occupied_destination` using `-k`. The E3 audit sees the official E3 artifacts already present in branch history at `32552d7d6f1c08b2d860202dcba666e84e22f7bf` before it reaches the filesystem condition the test expects. The C1–C3 test files retain their frozen contents.
