# TalOS — Navigație multi-robot cu Behavior Cloning și scut de siguranță

Lucrare de licență: **Adrian Diaconescu**  
Coordonator: **Prof. dr. Radu Tudor Ionescu**

**TalOS** studiază navigarea autonomă a unei flote de roboți cu cinematică Ackermann într-o zonă comună de conflict, combinând antrenarea prin *Behavior Cloning* (BC) cu un curriculum bazat pe dificultatea scenariilor (`CUR-1`), colectare perturbată DART și un scut determinist de siguranță în ROS 2 (`AEGIS`). Obiectivul este separarea curată între politica neuronală de control, estimarea odometriei și garanțiile de siguranță în buclă închisă.

---

## Stadiu curent (`C2+`, decembrie 2026)

După izolarea cauzală a eșecurilor inițiale (`0%` succes pe `D0`), intervenția **`D2` (`DART` cu $\sigma_\delta = 0{,}08\text{ rad}$ + mască `[3]` pe comanda anterioară de viteză, cu `v̂x` activ)** a fost evaluată complet în protocolul preregistrat **`CCR-05`** (`15` rulări: `3` regimuri × `5` semințe) pe benchmark-ul istoric înghețat (`50` scenarii `N=2` + `50` scenarii `N=5`):

- **Succes fizic la final (`N=5`, `u=3603`):** **84,00%** (`Curriculum`), **88,00%** (`Uniform`), **85,20%** (`Anti`), față de **100,00%** expert (`N=2`: `97,60–98,80%`).
- **Poarta `G-BC` (`DAgger: CUT`):** raportul `Uniform / expert` la `N=5, u=3603` este **`0,88 ≥ 0,80`**.
- **Contrastul primar `RQ1` (`Curriculum − Uniform`, `N=5, u=1201`):** medie **`+8,40 pp`**, IC 95% bootstrap pereche **`[−14,00, +35,20] pp`** (diferențe pe semințe `+22, −2, +56, −20, −14 pp`) → **neconcludent** statistic pe cele 5 semințe.
- **Limitări identificate:**
  - **Abateri de observabilitate la `N=5` (`admissibility_violation`, `20,8–21,6%` la `u=3603`):** diagnosticul [C3-01](thesis/results/c3_admissibility/report.md) (`500` episoade rerulate, identice cu `E1-v2`) arată că `84%` (`89/106`) sunt pierderi temporare ale vizibilității reperului, timpurii (mediana `14,6%` din orizont) și întotdeauna în afara zonei de conflict `Z1`; `101/106` episoade se încheie cu succes fizic fără contact. Impact: nu asupra siguranței, ci asupra localizării pe robotul real (odometria reziduală folosește reperul).
  - La generalizarea *zero-shot* pe `N=10` (`80` scenarii `heldout_n10`), succesul fizic este **`21,25–29,25%`**, dominat de prime contacte **robot–robot** (`67,50–73,75%`).

### Progresie experimentală (`N=5` pe `PolicyNet`)

| Etapă | Set de date & mască | Succes fizic (`N=5`) | Diagnostic principal |
|---|---|---:|---|
| `C1` · Baseline | `D0`, `[]` | `0,0%` | `98,8%` deadlock (inerție cauzală la pornire din cadre `pre-start_delay` + `obs[3]`) |
| `C2` · `CCR-04` | `D1`, `[3]` | `0,0%` | Pornire deblocată (`61,8%`), dar `100%` coliziuni cu peretele (*covariate shift*) |
| **`C2+` · `CCR-05`** | **`D2` (`DART 0,08`) + `[3]`** | **`84,00–88,00%`** | Coliziuni cu peretele reduse la `0,8–1,2%`; eșecul rămas devine **robot–robot** (`10,8–15,2%`) |
| **`C3` · `C3-02`** | **`D2 + [3] + AEGIS-Z1 + Follow`** | **`98,80–99,20%`** | **`0,00%` robot–robot** la `N=5` (`3,9–4,3%` veto/tick); **`84,75–88,50%`** la `N=10` (`10,7–11,6%` veto/tick) |

![Curbe de învățare E1-v2](thesis/results/e1_v2/success_vs_updates.png)

**Documente principale:**
- [Raportul complet `CCR05-04` (`E1-v2` și `E2`)](thesis/results/e1_v2/report.md)
- [Raportul `C3-02` (`PolicyNet D2 + AEGIS-Z1/Follow`)](thesis/results/c3_shield_sim2d/report.md)
- [Protocolul preînregistrat `CCR-05`](thesis/experiments/e1_curriculum/prereg_ccr05.md)
- [Rapoartele de etapă (`thesis/reports/`)](thesis/reports/)

---

## Structura repository-ului

| Director | Rol |
|---|---|
| [`thesis/`](thesis/) | Simulator 2D Ackermann (`sim2d/`), pipeline `DATA-1` / `CUR-1` / `PolicyNet` (`ml/`), experimente `E0`–`E2` și verificări `DoD` |
| [`workspace/`](workspace/) | Workspace ROS 2 Humble (`talos_core` C++20, `obs_builder`, `safety_shield`, `talos_bringup`) |
| [`iclp/`](iclp/) | Nucleul formal de siguranță **AEGIS** (specificație PlusCal/TLA+ și implementare C++20) |
| [`docker/`](docker/) | Mediu reproductibil ROS 2 Humble (`Dockerfile`, `docker-compose.yml`) |

---

## Următorii pași

1. **Diagnostic admisibilitate (`C3-01` — finalizat):** [raport](thesis/results/c3_admissibility/report.md) — `84%` (`89/106`) sunt pierderi timpurii ale vizibilității reperului în afara `Z1`; `101/106` episoade se încheie cu succes fizic fără contact. Urmează studierea robusteții localizării la abateri de la distribuția expertului (Sem. 2).
2. **`E3` · `Teacher-1a`:** politică cu atenție pe vecini pentru reducerea conflictelor robot–robot la `N=5` și `N=10`.
3. **Integrare `AEGIS` în ROS 2 + `ONNX` (`E5`):** conectarea politicii exportate din `D2` cu scutul `safety_shield` combinând rezervarea `AEGIS-Z1` cu anvelopa longitudinală `Follow` validată în `C3-02`.
