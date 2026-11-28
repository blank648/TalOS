# Poarta G-BC — rollout autonom al politicii BC

**DAgger: PARKED-E1**

La `N = 5`, **`BC_succes / expert_succes = 0.0000`**. Niciuna dintre cele trei politici Uniform finale nu a dus întreaga flotă la sosire în vreunul dintre cele 50 de episoade. Expertul a reușit în toate cele 50. Raportul este sub pragul preînregistrat de 0.80 pentru eliminarea DAgger. [Regula de decizie](../../experiments/e1_curriculum/prereg.md)

## Succes și moduri de terminare

Ratele sunt procente din episoadele admise de expert. Un succes cere ca toți agenții să ajungă la destinație. Pentru BC, fiecare celulă conține media și intervalul observat [min, max] pe semințele de antrenare `s ∈ {0, 1, 2}`. Expertul are o singură evaluare pe lot. Un episod poate avea atât o coliziune, cât și deadlock dacă, după impactul unui agent, ceilalți rămân blocați.

| Lot | Episoade | Politică | Succes (%) | Coliziuni (%) | Deadlock (%) | Timeout (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| N = 2 | 50 | Uniform@3828 | 0 [0, 0] | 8 [0, 24] | 94.67 [84, 100] | 0 [0, 0] |
| N = 2 | 50 | Expert | 100 | 0 | 0 | 0 |
| N = 5 | 50 | Uniform@3828 | 0 [0, 0] | 20 [0, 54] | 98 [94, 100] | 0 [0, 0] |
| N = 5 | 50 | Expert | 100 | 0 | 0 | 0 |
| heldout_n10 (N = 10) | 20 | Uniform@3828 | 0 [0, 0] | 53.33 [30, 85] | 100 [100, 100] | 0 [0, 0] |
| heldout_n10 (N = 10) | 20 | Expert | 100 | 0 | 0 | 0 |

Primele două loturi sunt cele din E1-baseline, cu indicii pari pentru doi agenți și impari pentru cinci în `rollout_eval`. Fiecare eșec al politicii rămâne în numitor. [Rezultate E1 pe semințe și checkpoint-uri](../e1_baseline/summary.json)

**N = 10 are rol strict informativ.** Am selectat primele 20 de scenarii admise cu `select_admitted_scenarios(10, 20, split="heldout_n10", allow_heldout_n10=True)`. Pe același lot, `evaluate_policy` a rezumat referința expertului cu `None` și a evaluat fiecare `runs/e1_baseline/seed_{0,1,2}/Uniform/checkpoint_003828.pt`, cu aceleași opțiuni de split. În ordinea semințelor de antrenare, 6, 9 și 17 episoade din 20 au inclus și o coliziune. [Evaluatorul de rollout](../../ml/eval/rollout.py)

### Evoluția Uniform pe cele 100 de episoade E1

La `s = 0`, sămânța din GIF-uri, politica are **25% episoade cu coliziune** și 91% cu deadlock la `u = 383`. La `u = 3828` are zero coliziuni și **100% deadlock**. Succesul rămâne zero la ambele checkpoint-uri. Pe toate cele trei semințe, coliziunile scad de la 29.67% [10, 54] la 14% [0, 39], iar deadlock-ul crește de la 88% [80, 93] la 96.33% [89, 100]. Dispariția coliziunilor la `s = 0` coincide cu incapacitatea politicii de a porni în cele două exemple finale. [Rezultate E1](../e1_baseline/summary.json)

## Ce arată traiectoriile

**Opririle impuse înainte de pornire intră în D0 ca demonstrații.** Cât timp `tick * dt < start_delay`, simulatorul aplică `_STOP = (0, 0)` în loc să consulte expertul. Generatorul înregistrează perechea `(obs56, u_app)` și în această perioadă. Aplicând condiția temporală pe fiecare agent din D0-train, am numărat 19 941 din 327 069 de cadre (6.10%) înainte de pornirea permisă. Toate au ambele componente ale etichetei zero. Astfel, printre exemplele de învățare din repaus se află opriri dictate de ceasul scenariului. [Simulator](../../sim2d/sim.py) · [Codificarea cadrelor D0](../../ml/dataset/generate.py)

**După pornirea permisă, comanda poate rămâne sub pragul actuatorului.** Viteza longitudinală estimată `v̂_x` și comanda anterioară aplicată `u_{v,t-1}` indică dacă vehiculul era în mișcare. În demonstrații, aceste variabile pot prezice eticheta prin persistență. O politică ce se bazează pe ele poate reproduce repausul chiar când trebuie să pornească. Diagnosticul exploratoriu din backlog consemnează `v_cmd ≈ 0.002–0.006 m/s`. În cele două traiectorii de mai jos, maximele tuturor comenzilor brute după întârzierea individuală sunt 0.0120 și 0.00795 m/s. Ambele rămân sub `v_eps = 0.02 m/s`, astfel încât `u_app.v = 0` la fiecare pas. Viteza reală și comanda longitudinală anterioară rămân zero. Acesta este un punct fix absorbant pentru mișcare în episoadele observate. Traseele verifică efectul pragului. Contribuția fiecăreia dintre cele două intrări rămâne o ipoteză de testat prin ablație. [Dinamica VEH-1](../../sim2d/vehicle.py) · [Diagnosticul din 28 noiembrie](../../BACKLOG_AND_STATUS.md)

*N = 2, sămânța de scenariu 9000000, Uniform@3828, s = 0.* Ambii agenți păstrează pozițiile inițiale. După 500 de pași de 0.02 s, simulatorul marchează ambii agenți cu `:DLK`.

![](failure_deadlock_u3828_n2.gif)

*N = 5, sămânța de scenariu 9000001, Uniform@3828, s = 0.* Zona Z1 este rezervată agentului 1 în ultimul cadru. Nici acesta nu avansează. Toți cei cinci agenți încheie cele 10 s cu viteza reală zero și starea `:DLK`.

![](failure_deadlock_u3828_n5.gif)

**Când politica pornește, erorile laterale pot duce la impact.** Pentru Uniform@383, `s = 0`, am parcurs în ordine scenariile admise E1 cu doi agenți și indice par. Primul cu mișcare și `:COL` la ultimul pas este 9000020. Ambii agenți intră din est și ating aproximativ 0.39 m/s. Agentul 1, cu traseu drept, atinge peretele la pasul 1053. Agentul 0, cu viraj la dreapta, ajunge în brațul vestic și atinge peretele la pasul 1452. Expertul termină cu ambii agenți pe aceeași sămânță. Deriva este compatibilă cu un *covariate shift* lateral. După o eroare de direcție, politica primește observații de pe propria traiectorie, iar demonstrațiile expertului pot conține puține exemple de redresare din asemenea poziții. Arbitrul nominal gestionează accesul în Z1. În acest rollout autonom lipsește un scut care să corecteze bracajul înainte ca vehiculul să atingă peretele.

![](failure_collision_u0383_n2.gif)

## Decizia pentru C2 și propunerea de card D1

DAgger rămâne parcat pentru E1 și este primul element tăiat la compresie conform AP §B.3. Rezultatele pe D0 rămân referința istorică. [Planul de tăieri](../../ARCHITECTURE_AND_PLAN.md) · [Backlog E1-full](../../BACKLOG_AND_STATUS.md)

Pentru C2 propunem preînregistrarea cardului **CCR-04 — pornirea din repaus în D1**, înainte de regenerare sau antrenare. Ipoteza este că eliminarea opririlor impuse și reducerea dependenței de viteza anterioară cresc succesul autonom la N = 5.

1. Construim D1 din aceleași episoade și împărțiri ca D0. Păstrăm pentru fiecare agent cadrele cu `tick * dt >= start_delay`, inclusiv opririle legitime în trafic. Publicăm numărul de cadre eliminate pe split și recalculăm normalizarea pe train.
2. Comparăm factorial filtrarea activă/inactivă și mascarea comună activă/inactivă a `u_{v,t-1}` și `v̂_x`. Mascarea fixează cele două intrări la zero după normalizare, atât la antrenare, cât și la rollout. Folosim semințe pereche, aceeași arhitectură, același buget de actualizări și aceleași scenarii pentru toate cele patru condiții.
3. Fixăm înaintea rulării contrastul primar între D1 cu mascare și controlul fără intervenții, pentru succesul Uniform la N = 5, pe cele cinci semințe E1-full. Cele două condiții cu o singură intervenție disting efectul filtrării de efectul mascării. Raportăm și rata pornirii după `start_delay`, deadlock-ul și coliziunile, astfel încât o creștere a mobilității însoțită de impacturi să fie vizibilă. Aceste comparații aparțin E1-full și vor avea rezultate proprii.
