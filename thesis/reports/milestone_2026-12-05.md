# TalOS — raport de jalon, 5 decembrie 2026

Sprintul 1 (`C1`) a închis toate cele cinci porți. Expertul a reușit în toate cele 1.000 de episoade admise în E0. În E1-baseline, politicile de *behavioral cloning* (BC) au avut 0% succes la finalul antrenării. Poarta `G-BC` a fost închisă prin executarea și raportarea evaluării autonome, cu verdictul `DAgger: PARKED-E1`.

## Arhitectură și porți

Arhitectura modulară `ML-1` separă politica, estimarea odometriei și scutul de siguranță. `talos_core` este nucleul unic C++20 pentru geometrie și construcția observației `obs56-v1`, partajat de simulatorul Python prin `talos_py` și de nodul ROS 2 `obs_builder`. În Docker, stiva ROS 2 a fost verificată e2e pe 500 de tick-uri, cu o abatere maximă de `2.38e-7` a observațiilor și o frecvență de circa 50 Hz. `FindAegisCore` caută nucleul AEGIS, iar în absența headerului stiva rulează în modul `PASSTHROUGH` verificat în C1. [Arhitectura de referință](../ARCHITECTURE_AND_PLAN.md) · [Testul ROS 2](../../workspace/src/talos_bringup/test/test_obs_parity.py)

`PolicyNet` are 15.682 de parametri și transformă 56 de intrări în comenzi de viteză și bracaj. `DATA-1` produce demonstrații ale expertului Pure Pursuit cu arbitraj geometric, etichete de comenzi aplicate și un scor de dificultate `C(e)`. `CUR-1` folosește același multiset de minibatch-uri și același număr de actualizări pentru fiecare regim.

| Poartă | Stare | Verificare |
| --- | --- | --- |
| `G-OBS` | Închisă · `PASS` | Replay `obs56` identic bit cu bit între C++ și Python. |
| `G-SIM` | Închisă · `PASS` | Replay determinist verificat prin SHA-256 și scenariu cu patru agenți fără coliziuni. |
| `G-EXP` | Închisă · `PASS` | E0, 200 de episoade admise per mărime de flotă. |
| `G-DATA` | Închisă · `PASS` | D0 verificat prin SHA-256, cu 327.069 de cadre `train`, 13,59% respingeri total și `std(C) ≥ 0.05` în fiecare treime. |
| `G-BC` | Închisă · `PASS` | Rollout autonom BC, comparație cu expertul și raportarea modurilor de eșec. |

[Starea porților și jurnalul Sprintului 1](../BACKLOG_AND_STATUS.md)

## E0 — expertul nominal (`G-EXP PASS`)

Succesul, coliziunile, timeout-ul și deadlock-ul se raportează pe episoadele admise. Rata de respingere folosește ca numitor toate încercările. [Rezultate E0 și blocuri de semințe](../results/e0_expert/summary.json)

| N | Admise / încercări | Succes | Coliziuni | Timeout | Deadlock | Respingere |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200 / 200 | 100% | 0% | 0% | 0% | 0% |
| 2 | 200 / 200 | 100% | 0% | 0% | 0% | 0% |
| 3 | 200 / 203 | 100% | 0% | 0% | 0% | 1,48% |
| 5 | 200 / 222 | 100% | 0% | 0% | 0% | 9,91% |
| 10 | 200 / 454 | 100% | 0% | 0% | 0% | 55,95% |

În total, expertul a obținut **1.000/1.000 de succese** pe episoadele admise, cu zero coliziuni, timeout-uri și deadlock-uri.

## E1-baseline — succes în funcție de actualizări

Protocolul preînregistrat fixează D0 și trei triplete de semințe (`0`, `1`, `2`). În prima fază, regimurile `Uniform`, `Curriculum` și `Anti` diferă numai prin ordinea celor 1.276 de minibatch-uri. Urmează două treceri în aceeași ordine pentru toate regimurile, până la `U = 3828`. Fiecare rulare are zece checkpoint-uri și o evaluare separată la frontiera `u = 1276`. Fiecare evaluare folosește aceleași 100 de episoade admise din `rollout_eval`, câte 50 la `N = 2` și `N = 5`. Succesul cere sosirea tuturor agenților fără coliziune înainte de timeout. [Protocolul E1-baseline](../experiments/e1_curriculum/prereg.md)

Graficul prezintă media și intervalul observat `[min, max]` pe trei semințe. Expertul are 100% succes pe lotul E1. La `u = 1276` și `u = 3828`, toate cele trei regimuri au succes mediu 0% `[0%, 0%]`, iar diferențele pereche Curriculum − Uniform și Curriculum − Anti sunt de 0 puncte procentuale la ambele mărimi de flotă. Comparația este descriptivă. [Figura în format PDF](../results/e1_baseline/success_vs_updates.pdf) · [Rezultatele E1 în format JSON](../results/e1_baseline/summary.json)

![](../results/e1_baseline/success_vs_updates.png)

## G-BC — verdict și moduri de eșec

La `N = 5`, cele trei politici Uniform finale au avut 0% succes, iar expertul 100% pe aceleași 50 de episoade. **`BC_succes / expert_succes = 0.0000`**, sub pragul preînregistrat `0.80`, deci **`DAgger: PARKED-E1`**. Lotul `heldout_n10` este informativ. Pe cele 20 de episoade admise, politicile Uniform finale au în medie 0% succes, 53,33% coliziuni și 100% deadlock. Un episod poate contribui la ambele rate de eșec. [Raportul porții G-BC](../results/g_bc/report.md)

Două mecanisme pot explica blocarea la pornire. Înainte de `start_delay`, simulatorul impune comanda zero, iar D0 înregistrează aceste opriri în 19.941 de cadre `train` (6,10%). După pornirea permisă, politica poate continua să prezică repausul pe baza vitezei estimate `v̂_x` și a comenzii aplicate anterior `u_{v,t-1}`. În cele două exemple finale de mai jos, comenzile brute rămân sub pragul actuatorului `v_eps = 0.02 m/s`, astfel încât viteza reală și comanda longitudinală aplicată rămân zero. Traiectoriile arată efectul pragului, iar contribuția intrărilor urmează să fie testată prin ablație.

La checkpoint-ul timpuriu `u = 383`, agenții pot porni, devia lateral și lovi pereții. Traiectoria este compatibilă cu *covariate shift*: odată ce politica deviază de la traseul expertului, primește observații din poziții cu puține exemple de redresare în demonstrații.

- [Coliziune, Uniform@383, `N = 2`, scenariul 9000020](../results/g_bc/failure_collision_u0383_n2.gif)
- [Deadlock, Uniform@3828, `N = 2`, scenariul 9000000](../results/g_bc/failure_deadlock_u3828_n2.gif)
- [Deadlock, Uniform@3828, `N = 5`, scenariul 9000001](../results/g_bc/failure_deadlock_u3828_n5.gif)

## Limite și schimbări de contract

- **Admiterea scenariilor.** La `N = 10`, rata de respingere a fost **55,95–60,40%**, de la E0 la lotul D0 `heldout_n10`. Rezultatele expertului și ale politicilor sunt condiționate de admitere. [E0](../results/e0_expert/summary.json) · [Jurnalul G-DATA](../BACKLOG_AND_STATUS.md)
- **Domeniu simulat.** Sprintul 1 modelează o singură zonă de conflict, `K = 1` (`Z1`). `R-STEER` rămâne deschis până la calibrarea `steer_gain` în Labs 7+. Planul prevede regenerarea datelor înainte de E3 dacă valoarea calibrată diferă cu peste 10% de valoarea implicită `1.0`. [Planul și riscurile](../ARCHITECTURE_AND_PLAN.md)
- **Export ONNX.** `S1-21` a fost tăiat preventiv la treapta #1 din C1. Rezultatele BC din jalon provin din evaluarea Python cu `PolicyNet`. [Scara de tăieri C1](../BACKLOG_AND_STATUS.md)
- **CCR-uri aplicate.** `CCR-01` a introdus scenariul civil industrial și a planificat `TASK-1` pentru `C3/C4`. `CCR-02` a aliniat pragurile de vizibilitate (cel puțin două raze) și de degajare (cel puțin 0,048 m la reper) cu geometria înghețată. `CCR-03` a mărit raza vecinilor de la 3 la 6 m și a introdus filtrarea capului de coloană și a liderului imediat pe benzile de intrare. [Jurnalul CCR](../BACKLOG_AND_STATUS.md)
- **`CCR-04` propus pentru C2.** Cardul D1 prevede o comparație factorială 2 × 2 între filtrarea cadrelor pre-`start_delay` și mascarea comună a `v̂_x` și `u_{v,t-1}`. Se păstrează opririle legitime, se recalculează normalizarea pe `train` la filtrare și se fixează scenariile, semințele pereche și bugetul de actualizări. Contrastul primar propus compară succesul Uniform la `N = 5` între intervenția combinată și control. [Propunerea D1](../results/g_bc/report.md)

Comenzile de verificare și de reproducere a experimentelor sunt în [ghidul de reproducere](../README.md#reproducere).
