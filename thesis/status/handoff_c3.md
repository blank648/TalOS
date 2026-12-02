# Retrospectivă C2 și predare către C3 (`S2-06`)

- **Data închiderii `C2`:** `2026-12-02` *(planificat `2026-11-30` – `2026-12-14`, termen UBC `2026-12-15`; închis cu **12 zile avans**)*
- **Branch activ & tag livrare:** branch izolat **`c2/ccr04-d1`**, tag `ubc-2026-12-15` *(branch-ul `main` @ `189bc8e` și tagul `milestone-2026-12-05` @ `81a50a7` rămân congelate până la feedback-ul **Prof. dr. Radu Tudor Ionescu**)*
- **Livrabil tehnic:** [`reports/ubc_2026-12-15.md`](../reports/ubc_2026-12-15.md) și ghidul actualizat [`README.md`](../README.md)

---

## 1. Bilanț cantitativ Ciclul C2

| Metrică | Valoare observată | Note |
|---|---|---|
| Tichete `C2` (`S2-01`–`S2-06`) | `6 / 6` **`DONE`** (`0 CUT`, `0 CARRY`) | Executat integral, zero tăieri din scara `C2` |
| Ore nucleu / buget `C2` | `11.5 h / 11.5 h` (`100%`) | `0.0 h` rămase; `BI` inițial `+15.5 h` @ `25 h` |
| Porți `C2` | **`2 / 2 PASS`** (`G-D1`, `G-E1F`) | Total cumulat `C1 + C2`: **`7 / 7 PASS`** |
| Verificare `dod.py --selftest` | `31` tichete (`25 S1 + 6 S2`) | Toate artefactele `C1` (`D0`, `E0`, `E1-baseline`, `ep_small.npz`) neatinse |
| Rulări ML noi în `C2` | `20` `Uniform` (`CCR-04`, `71.940` upd.) + `10` `Curr/Anti` (`35.970` upd.) + `15` eval `heldout_n10` | Cele `5` rulări `Uniform` (`D1 + []`) reutilizate fără re-antrenare în `E1-full` |

### Livrabile și commituri `C2` pe `c2/ccr04-d1`

| Tichet | Commit | Livrabil / Verdict |
|---|---|---|
| `S2-01` | `10293b9` | Pre-înregistrare `prereg_ccr04.md` + registru `dod.py`/`dod_registry.yaml` (`31` tichete) |
| `S2-02` | `2e67866` | Dataset derivat `D1` (`307.128` `train` / `19.941` eliminate), paritate bit-cu-bit pe `8` câmpuri |
| `S2-03` | `6e0c5ba` | `preprocess_obs` (mască `[3]`, `v̂_x` activ), `max_third_batches=(398,401,400)` (`U=3597`), diagnostice pornire/repornire (`54` teste) |
| `S2-04` | `2d59b55` | **Poarta `G-D1 PASS`:** `S11 − S00 = 0,00 pp`, prima pornire `2,5% → 61,8%` (`N=5`) / `0,0% → 88,8%` (`N=2`), coliziuni `25,6% → 100,0%` (`N=5`), selectat `D1 + []` |
| `S2-05` | `dfeb1c0` | **Poarta `G-E1F PASS`:** `E1-full` (`0%` `N=5`, `1,2–2,4%` `N=2`, toate IC 95% includ `0`) + `E2` `heldout_n10` (`0%` pe `80` scenarii vs `100%` expert) |
| `S2-06` | `c2/ccr04-d1` (`ubc-2026-12-15`) | Raport UBC [`ubc_2026-12-15.md`](../reports/ubc_2026-12-15.md), [`README.md`](../README.md), [`BACKLOG_AND_STATUS.md`](../BACKLOG_AND_STATUS.md), `handoff_c3.md` |

---

## 2. Decizii și elemente de consemnat în `../DECIZII.md` (acțiune Orchestrator)

1. **Închidere `C2` în avans (`2026-12-02`) pe branch izolat `c2/ccr04-d1` + tag `ubc-2026-12-15`:** `6/6` tichete `DONE`, `main` (`189bc8e`) și `milestone-2026-12-05` (`81a50a7`) rămân congelate până la feedback-ul **Prof. dr. Radu Tudor Ionescu**.
2. **Rezultat `CCR-04` / `G-D1 PASS` (`AP-1.2`, `2d59b55`):** auditul `ASTRA` (`APPROVE WITH REVISIONS`) a protejat cuplajul longitudinal `ML-1` prin păstrarea `obs56[0]` (`v̂_x`) activ; `D1` + mascarea `[3]` au rezolvat inerția de pornire (`2,5% → 61,8%` la `N=5`; `0,0% → 88,8%` la `N=2`), demascând eșecul de nivel 2 — coliziuni din *covariate shift* fără scut (`25,6% → 100,0%` la `N=5`). Regula preînregistrată (`S11 − S10 = 0,00 pp ≤ 5,0 pp`) a selectat `D1 + []`.
3. **Rezultat `G-E1F PASS` (`dfeb1c0`, `E1-full` + `E2`):** efect nul RQ1 în BC offline pur pe `PolicyNet` (`15.682` param.) la `U = 3.597` (`0%` la `N=5`, `1,2% / 1,6% / 2,4%` la `N=2`, toate IC `95%` conținând `0`), și `0%` zero-shot pe `80` scenarii `heldout_n10` (`DAgger: PARKED-E1` menținut).
4. **Punct de decizie pentru Prof. dr. Radu Tudor Ionescu în `C3`:** stabilirea priorității între: (i) activarea unui experiment comparativ `BC + scut AEGIS` / evaluare `DAgger` condiționată și (ii) trecerea directă la **`E3` (Teacher privilegiat `1a/1b` → Student)** pe `D1` + integrarea `iclp/cpp_shield/` în ROS 2.
5. **Restanțe tehnice pre-`E3`/`E4` (din contextul `C1`/`C2`, 0 h consumate în `C2`):**
   - integrarea scutului `AEGIS` (`iclp/cpp_shield/`, `b4d72e1`) în `workspace/src/safety_shield/` (`FindAegisCore`);
   - actualizarea extrinsecă reală LiDAR (`ψ_l = π`, `sa_labs/` `fae979d`) în `obs_builder` și calibrarea `R-STEER` (`steer_gain`);
   - reluarea exportului ONNX (`S1-21`) cu înglobarea statisticilor `z`-score înainte de profilarea pe i.MX95.

---

## 3. Checklist de intrare în `C3` (`15 dec – 31 ian`, capacitate redusă în sesiune)

- [ ] **Întâlnire Prof. dr. Radu Tudor Ionescu & trimitere aplicație UBC MSc (`15 dec`):** prezentarea pachetului [`reports/ubc_2026-12-15.md`](../reports/ubc_2026-12-15.md) și decizia asupra merge-ului `c2/ccr04-d1 → main`.
- [ ] **Orchestrator (`../DECIZII.md`):** consemnarea închiderii `C2`, rezultatelor `G-D1` / `G-E1F` și a direcției aprobate pentru `C3`.
- [ ] **Planificare atomică `C3` (Track D + Track H):** integrare `AEGIS` (`iclp/cpp_shield/`), calibrări hardware (`ψ_l = π`, `steer_gain`), cardul `TASK-1` (`CCR-01`, `16 h`) și pregătirea `E3` (`Teacher-1a/1b` pe `D1`).
