# Retrospectivă C1 și predare către C2 (`S1-23`)

- **Data închiderii `C1`:** `2026-11-30` *(Sprint 1 planificat `2026-11-21` – `2026-12-05`; închis cu **5 zile avans** față de jalonul din 5 decembrie)*
- **Livrabil jalon:** [`reports/milestone_2026-12-05.md`](../reports/milestone_2026-12-05.md), [`README.md`](../README.md), [`Makefile`](../Makefile) (`repro-smoke`) — commit `81a50a7`, tag `milestone-2026-12-05`
- **Responsabil predare:** PM (`S1-23`) → către **Orchestrator** și echipele **`C2` (`6 – 14 dec 2026`)**

---

## 1. Sumar cantitativ Sprint 1 (`C1`)

| Metrică | Valoare observată | Observații |
|---|---:|---|
| Tichete `S1` totale (`S1-00b`, `S1-00`–`S1-23`) | `24` | `23` **`DONE`**, `1` **`CUT`** (`S1-21` stretch), `0` **`CARRY`** |
| Ore nucleu realizate / buget nucleu | `55.5 h / 55.5 h` (`100%`) | `0.0 h` rămase; `BI` inițial `+11.0 h` pe calea critică la `45 h` (`+21.0 h` la `55 h`) |
| Porți Sprint 1 atinse | **`5 / 5 PASS`** | `G-OBS`, `G-SIM`, `G-EXP`, `G-DATA`, `G-BC` (închisă pe `29 nov`, 3 zile avans) |
| Dataset `D0` (`thesis/data/d0/`) | `833` episoade / `852.465` cadre (`19` shard-uri) | `train` `649` (`327.069`), `val` `52` (`30.862`), `test` `52` (`30.321`), `heldout_n10` `80` (`464.213`); respingere totală `13.59%` (`N=10`: `60.40%`) |
| Expert `E0` | `833 / 833` în `D0`; `1000 / 1000` în raportul `E0` | `0` coliziuni, `0` timeout-uri, `0` deadlock-uri pe episoadele admise |
| Baseline `E1` (`S1-16`, `0876f06`) | `0% [0, 0]` succes (`u=1276` și `u=3828`) | `9` rulări (`3` semințe `{0,1,2}` × `{Curriculum, Uniform, Anti}`), `U = 3828`, `|L| = 1276`, `90` checkpoint-uri |
| Poarta `G-BC` (`S1-17`, `553f2a4`) | `BC_succes / expert_succes = 0.0000 < 0.80` (`N=5`) | Verdict oficial: **`DAgger: PARKED-E1`** (`N=2`: `8%` col / `94.67%` dlk; `N=5`: `20%` col / `98%` dlk; `heldout_n10`: `53.33%` col / `100%` dlk) |
| Integrare ROS 2 Docker (`S1-19`) | `PASS` | `colcon build` + `smoke.sh` pe fixture `ep_small.npz` (`N=4`, `1274` tick-uri) |
| Smoke reproducibilitate (`make -C thesis repro-smoke`) | `exit 0` în `3.10 s` | Generează `2.482` cadre `train` (`N=2`), antrenează `Uniform` (`seed=0`, `27` actualizări), evaluează pe `2` scenarii `N=2`, arbore git curat |

---

## 2. Starea porților Sprint 1

| Poartă | Status | Evidență / Commit & Artefacte | Note de predare |
|---|---|---|---|
| `G-OBS` | **`PASS`** | Contract `obs56-v1` + `talos_core` C++/pybind11 + calibrări `CCR-02`, `CCR-03` | Neschimbat în `C1`; în `C2`, `CCR-04` evaluează mascarea post-normalizare a `(v̂_x, u_{v,t-1})` fără schimbarea schemei fizice `obs56-v1` |
| `G-SIM` | **`PASS`** | Simulator `2D` + pod ROS 2 (`S1-19`) verificat în container (`colcon build`, `smoke.sh`) | Fixture `thesis/tests/fixtures/ep_small.npz` congelat |
| `G-EXP` | **`PASS`** | Expert `Pure Pursuit + GeometricPriority + NominalArbiter` (`0` coliziuni/deadlock/timeout pe `D0` și `E0`) | Respingerile de generare cresc la densitate mare (`60.40%` la `N=10` în `D0`) |
| `G-DATA` | **`PASS`** | Dataset `D0` (`64c567a`) + `batches.py` (`28b5800`, `batch_multiset_hash` identic între regimuri) | `U = 3828`, `|L| = 1276`, `dropped_frames = 413` cu `batch_seed=42` |
| `G-BC` | **`PASS`** | Protocol `S1-15` (`3df5fe3`), `E1` (`0876f06`), raport `G-BC` (`553f2a4`), livrabil `S1-22` (`81a50a7`) | **`DAgger: PARKED-E1`** activ; primul element tăiat în orice compresie (`AP §B.3`) |

---

## 3. Lecții operaționale DTGK din `C1`

1. **Înghețarea timpurie a interfețelor (`S1-00b`, `dod.py`) previne deriva de contract:** verificarea automată pe `allowed_paths`, hash-uri și artifacte (`tools/dod.py`) a blocat modificările neintenționate și a impus separarea curată între contract (`obs56-v1`, `CUR-1`, `DATA-1`) și implementare.
2. **Audituri izolate `ASTRA` pe tichete matematice și de eșantionare (`S1-06`, `S1-12`):** review-ul dedicat a prins defecte subtile înainte de generarea `D0` și rularea `E1` (ex. în `S1-12`: echilibrul tăieturilor între treimi la `<= 1` episod și eliminarea condiționării permutării `Uniform`, refăcut în `28b5800`).
3. **Diagnostice empirice PM înainte de porți (`CCR-02`, `CCR-03`):** verificările analitice cu `talos_py.raycast` și rulările PM pe `500` episoade au rezolvat respingerile mari la generare (`N=5`: `57.5% → 1%`, `N=10`: `100% → 10%` în audit; `8.20%` / `60.40%` pe `D0`) fără a schimba schema `obs56-v1`.
4. **Rularea completă `repro-smoke` și verificările în medii izolate:** ținta `Makefile` (`repro-smoke`) rulează atomic în `runs/repro_smoke/` fără a murdări datele `D0` sau arborele Git.

---

## 4. Decizii de consemnat în `../DECIZII.md` (acțiune Orchestrator)

> [!NOTE]
> `AP §D` (punctele 1–9) și `CCR-01` (`AP-1.1`) sunt deja consemnate în [`../DECIZII.md`](../../DECIZII.md). Elementele de mai jos trebuie adăugate în `../DECIZII.md` de către Orchestrator (nu au fost scrise direct de PM în `S1-23` conform restricțiilor de cale).

| Element | Conținut de consemnat în `../DECIZII.md` | Referință `C1` |
|---|---|---|
| Închidere `C1` & jalon 5 dec | Sprint 1 (`21 nov – 5 dec`) închis în avans pe `2026-11-30`; `23/24` tichete `DONE`, `S1-21` **`CUT`** (stretch), `0` `CARRY`; tag `milestone-2026-12-05` pe `81a50a7` (`S1-22`). | `S1-22` (`81a50a7`), `S1-23` |
| `CCR-02` (`2026-11-23`) | Alinierea pragurilor `S1-03` (c) și (d) la geometria analitică exactă a stâlpului `0.10×0.10 m` la `(±0.75, ±0.75) m` (`≥ 2 raze`, marjă `≥ 0.048 m` față de stâlp, `≥ 0.05 m` față de pereți), fără modificarea codului sau YAML. | `thesis/BACKLOG_AND_STATUS.md` §5 |
| `CCR-03` (`2026-11-25`) | Scalare `R_nb: 3.0 m → 6.0 m` și filtrare pe benzile de intrare în amonte de `Z1` în `select_neighbors`, păstrând `obs56-v1` (56 intrări) și `scene_4nbrs.json` bit-identic. | Commit `743acb8` |
| Verdict `G-BC` (`2026-11-29`) | **`DAgger: PARKED-E1`** (`BC_succes / expert_succes = 0.0000 < 0.80` la `N = 5`; `0/50` pe fiecare sămânță `{0, 1, 2}` vs `50/50` expert). Rămâne primul element tăiat în orice compresie (`AP §B.3`). | `S1-17` (`553f2a4`), `milestone_2026-12-05.md` |
| Propunere `CCR-04` (`C2`) | Card de design factorial `D1` `2×2` pentru `C2`: **(a)** filtrare cadre `tick * dt >= start_delay` (păstrând opririle legitime în trafic, cu recalcularea normalizării pe `train`) × **(b)** mascare comună la `0` după normalizare a `(v̂_x, u_{v,t-1})` la antrenare și rollout, cu contrast primar Uniform `N = 5` pe `5` semințe `E1-full`. Necesară aprobare înainte de implementarea în `C2`. | `results/g_bc/report.md` L50–54, `milestone_2026-12-05.md` L61 |
| Notă disponibilizare model (`C1`) | `gpt-6.2-terra` indisponibil pe contul Codex în `S1-00b`; înlocuit permanent în `AP §C` cu `Gemini 4 Neon` / `gpt-6.2-sol`. | `status/model_calibration.md`, `AP §C` |

---

## 5. Checklist de intrare în `C2` (`6 – 14 dec 2026`) și jalon UBC (`15 dec`)

- [x] **Orchestrator:** Actualizat [`../DECIZII.md`](../../DECIZII.md) cu deciziile din §4 (închidere `C1`, `CCR-02`, `CCR-03`, `DAgger: PARKED-E1`, propunere reală `CCR-04`, rutare fără `gpt-6.2-terra`).
- [ ] **Aprobare `CCR-04` (Adrian + review izolat `ASTRA`):** Audit `codex / gpt-6.2-astra` și decizie formală asupra designului factorial `D1` `2×2` — **(a)** filtrare cadre `tick * dt >= start_delay` (cu recalcularea normalizării pe `train`) × **(b)** mascare comună la `0` după normalizare a `(v̂_x, u_{v,t-1})`, cu contrast primar Uniform `N = 5` pe `5` semințe `E1-full` — inclusiv verificarea riscului arhitectural `ML-1` al mascării lui `v̂_x` față de cuplajul cu `ResidualOdomNet` (Sem. 2), înainte de generarea `D1` și rulările `E1-full`.
- [ ] **Verificare mediu & Docker la start `C2`:** Validare sincronizare `origin/main` cu tag-ul `milestone-2026-12-05` și păstrarea artefactelor congelate (`D0`, `E0`, `E1`, `ep_small.npz`) nemodificate.
- [ ] **Planificare tichete `C2`:** Prioritizare epică `E1-full` (`0%` → diagnosticul deadlock `D1`), `DAgger` păstrat **`PARKED-E1`** până la o eventuală depășire a pragului `G-BC`, și pregătirea raportării intermediare pentru UBC (`15 dec`).
