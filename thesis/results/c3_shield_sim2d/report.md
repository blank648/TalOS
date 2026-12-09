# C3-02 · PolicyNet D2 cu scut Z1 și Follow în SIM-1

Evaluare pe loturile CCR-05 înghețate. Pentru fiecare mod și regim au fost evaluate cele cinci semințe de antrenare 0–4 la u=3603, cu normalizarea D2/train și masca `[3]` din checkpoint, fără zgomot DART.

Paritate `passthrough` cu E1-v2 **1.950/1.950**. Succesul fizic, abaterea de admisibilitate, primul contact, deadlock-ul și timeout-ul coincid pentru fiecare episod.

Ratele de episod și de prim contact au ca numitor toate episoadele din rând. Timpul normalizat este media rapoartelor față de expert pe perechile cu succes fizic pentru ambele politici. Rata de veto pe tick folosește toate apelurile politicii după startul agentului. Rata de veto pe episod numără episoadele cu cel puțin un veto.

## N=5 · `rollout_eval`

Fiecare rând include 250 de episoade.

| Regim | Mod | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | Simultan | Deadlock | Timeout | Timp norm. | Perechi | Veto/tick | Veto/episod |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | `passthrough` | 88.00% | 67.60% | 21.60% | 1.20% | 10.80% | 0.00% | 3.60% | 0.00% | 0.9480 | 220 | 0.00% | 0.00% |
| Uniform | `aegis_z1` | 93.20% | 66.40% | 27.20% | 1.20% | 5.60% | 0.00% | 1.20% | 0.00% | 1.0147 | 233 | 2.88% | 99.60% |
| Uniform | `aegis_z1_follow` | 98.80% | 71.20% | 27.60% | 1.20% | 0.00% | 0.00% | 1.20% | 0.00% | 1.0145 | 247 | 4.06% | 100.00% |
| Curriculum | `passthrough` | 84.00% | 64.00% | 20.80% | 0.80% | 15.20% | 0.00% | 4.80% | 0.00% | 0.9350 | 210 | 0.00% | 0.00% |
| Curriculum | `aegis_z1` | 92.00% | 62.80% | 29.60% | 0.40% | 7.60% | 0.00% | 1.60% | 0.00% | 1.0128 | 230 | 2.94% | 98.80% |
| Curriculum | `aegis_z1_follow` | 99.20% | 70.40% | 28.80% | 0.80% | 0.00% | 0.00% | 0.80% | 0.00% | 1.0127 | 248 | 4.32% | 100.00% |
| Anti | `passthrough` | 85.20% | 69.20% | 17.60% | 0.80% | 14.00% | 0.00% | 4.80% | 0.00% | 0.9438 | 213 | 0.00% | 0.00% |
| Anti | `aegis_z1` | 94.80% | 70.80% | 24.40% | 0.80% | 4.40% | 0.00% | 1.60% | 0.00% | 1.0134 | 237 | 2.78% | 99.20% |
| Anti | `aegis_z1_follow` | 99.20% | 74.40% | 24.80% | 0.80% | 0.00% | 0.00% | 0.80% | 0.00% | 1.0133 | 248 | 3.94% | 100.00% |

## N=10 · `heldout_n10`

Fiecare rând include 400 de episoade.

| Regim | Mod | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | Simultan | Deadlock | Timeout | Timp norm. | Perechi | Veto/tick | Veto/episod |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | `passthrough` | 29.25% | 14.25% | 35.25% | 3.25% | 67.50% | 0.00% | 25.50% | 0.50% | 0.9336 | 117 | 0.00% | 0.00% |
| Uniform | `aegis_z1` | 33.50% | 19.00% | 39.50% | 0.00% | 66.50% | 0.00% | 15.50% | 0.00% | 1.0201 | 134 | 2.65% | 100.00% |
| Uniform | `aegis_z1_follow` | 88.50% | 49.25% | 44.50% | 4.00% | 3.00% | 0.00% | 7.75% | 0.00% | 1.0218 | 354 | 10.65% | 100.00% |
| Curriculum | `passthrough` | 21.25% | 10.25% | 36.50% | 4.75% | 73.75% | 0.00% | 29.25% | 1.00% | 0.8783 | 85 | 0.00% | 0.00% |
| Curriculum | `aegis_z1` | 26.75% | 15.25% | 37.50% | 0.00% | 73.00% | 0.00% | 22.50% | 0.25% | 1.0160 | 107 | 2.94% | 100.00% |
| Curriculum | `aegis_z1_follow` | 87.75% | 50.25% | 42.25% | 4.00% | 2.75% | 0.00% | 7.75% | 0.00% | 1.0181 | 351 | 11.62% | 100.00% |
| Anti | `passthrough` | 24.00% | 12.25% | 33.00% | 2.50% | 73.50% | 0.00% | 28.50% | 1.00% | 0.9121 | 96 | 0.00% | 0.00% |
| Anti | `aegis_z1` | 29.00% | 16.50% | 37.50% | 0.00% | 71.00% | 0.00% | 16.75% | 0.00% | 1.0168 | 116 | 2.62% | 100.00% |
| Anti | `aegis_z1_follow` | 84.75% | 52.00% | 40.50% | 3.50% | 4.50% | 0.00% | 11.00% | 0.00% | 1.0192 | 339 | 11.63% | 100.00% |
