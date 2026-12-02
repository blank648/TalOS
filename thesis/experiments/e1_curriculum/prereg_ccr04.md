# Preînregistrare C2 — CCR-04 și E1-full

Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu.

Protocolul aplică `CCR-04` din AP-1.2 (§A.3–A.5.2) și porțile `G-D1` și `G-E1F` din [planul C2](../../BACKLOG_AND_STATUS.md) (§2b). Factorialul testează dacă filtrarea cadrelor premergătoare plecării și eliminarea istoriei comenzii longitudinale din intrarea politicii îmbunătățesc succesul în rollout. E1-full testează RQ1, efectul ordinii minibatch-urilor la un număr egal de actualizări.

## Design factorial 2×2 (CCR-04)

Factorul A este datasetul (`D0` sau `D1`). Factorul B este masca (vidă `()` sau exclusivă `(3,)`). Pentru fiecare dataset se folosesc statisticile `z`-score din propriul `norm.json`, estimate pe split-ul `train`. După normalizare se fixează exclusiv `z[..., 3] = 0` pentru `obs56[3]` (`u_{v,t-1}`, comanda longitudinală aplicată la tick-ul anterior), la antrenare și la inferență, inclusiv din memorie, checkpoint și replay-ul frontierei. Masca vidă păstrează toate intrările normalizate.

| Celulă | Factor A | Factor B |
|---|---|---|
| `S00` | `D0` | `∅` |
| `S01` | `D0` | mască `[3]` |
| `S10` | `D1` | `∅` |
| `S11` | `D1` | mască `[3]` |

**`v̂_x = obs56[0]` rămâne activ în toate cele patru celule**, păstrând cuplajul `ML-1` cu `ResidualOdomNet` pentru Semestrul 2.

## Derivarea și paritatea D1 (DATA-1)

`D1` pornește din `data/d0/` în regim read-only și păstrează aceleași episoade, agenți, split-uri, scoruri `C(e)` și faze de eșantionare per episod și agent. Reține rândurile cu `tick * dt >= start_delay[agent]`, inclusiv cadrul la egalitate și toate opririle legitime ulterioare în trafic. Aplică același selector tuturor matricelor `DATA-1` (`obs56`, `act`, `scan360`, `nbrs_all`, `ep_id`, `agent_id`, `tick`, `C`). Recalculează `n_frames` în `episodes.jsonl`, inventarul, contoarele și checksum-urile din `manifest.json` și statisticile de normalizare din `norm.json` exclusiv pe `D1/train`.

| Split | Cadre eliminate | Cadre păstrate |
|---|---:|---:|
| `train` | 19.941 | 307.128 |
| `val` | 1.590 | 29.272 |
| `test` | 1.701 | 28.620 |
| `heldout_n10` | 12.167 | 452.046 |

Înainte de antrenare verificăm obligatoriu toate contoarele, paritatea bit-cu-bit pentru rândurile păstrate după cheia `(ep_id, agent_id, tick)` și integritatea `D0`. Split-ul `heldout_n10` este rezervat evaluării informative E2, cu excludere din antrenare și din selecția brațului sau a modelului.

## Plan de antrenare și buget (CUR-1 și MODEL-1)

Pentru `s ∈ {0, 1, 2, 3, 4}` fixăm `init_seed = batch_seed = s`. Toate celulele folosesc `PolicyNet` (MLP 56 → 128 → 64 → 2, ReLU și ieșiri sigmoid/tanh, **15 682 parametri**), MSE pe acțiunile normalizate `(v/v_max, δ/δ_max)` și `AdamW(lr=1e-3, wd=1e-4)`, cu buget fix și fără early stopping.

Ordonăm episoadele de antrenare după `(C, ep_id)` și formăm trei grupuri consecutive cu număr de cadre echilibrat, cu limite între episoade conform CUR-1. Amestecăm cadrele în fiecare treime cu `batch_seed`, formăm minibatch-uri întregi cu `B = 256` și reținem primele **398/401/400** în ordine ușor/mediu/greu (`max_third_batches = (398, 401, 400)`), după care concatenăm listele în `L`. Contorizăm resturile și minibatch-urile peste plafon. Frontiera Fazei 1 este `|L| = 1199`, la `u = 1199`. În factorial, Faza 1 parcurge permutarea globală `π_u(L)` a regimului `Uniform`. În Faza 2 se repetă aceeași permutare comună `π_c(L)` de `E_c = 2` ori. Endpoint-ul este **`u = 3597`**, cu `U = (1 + E_c) × |L| = 3597`.

Salvăm exact 10 checkpoint-uri la `round(k * 3597 / 10)`, pentru `k = 1, …, 10`.

```text
360, 719, 1079, 1439, 1798, 2158, 2518, 2878, 3237, 3597
```

Factorialul cuprinde 4 celule × 5 semințe, adică **20 antrenări `Uniform` și 71.940 de actualizări**. Pe același dataset și aceeași sămânță, cele două măști folosesc aceleași greutăți inițiale și același plan al minibatch-urilor. Între datasete aliniem bugetul și numărul minibatch-urilor din fiecare treime.

## Lotul de rollout și contrastul primar

Folosim în buclă închisă același lot `rollout_eval` pentru celule, semințe, regimuri și expert. Din spațiul disjunct `9_000_000 + i`, începând cu `i = 0`, luăm în ordine crescătoare primele 50 de scenarii admise de expert pentru fiecare grup: indici pari la `N = 2`, indici impari la `N = 5`. Înghețăm lista de perechi (N, sămânță) înainte de evaluarea politicilor. Politica controlează toți agenții în aceleași condiții de simulare și arbitraj ca expertul.

Succesul este fracția episoadelor în care toți agenții trec linia de sosire fără coliziune până la `T_max(N) = 30 + 9 × N` secunde (`T_max = 75 s` la `N = 5`). Păstrăm toate cele 50 de episoade din fiecare grup în numitor, inclusiv eșecurile politicii.

**Contrastul primar unic** este diferența de succes în puncte procentuale `(D1 + mască [3]) − (D0 + mască vidă)`, adică `S11 − S00`, la `N = 5`, `u = 3597`, în regimul `Uniform`. Publicăm cele cinci diferențe pereche, media lor și IC 95% bootstrap percentilă pereche. Reeșantionăm cu înlocuire cinci indici de sămânță ai diferențelor pereche, de `10.000` de ori cu `rng = 0` (`numpy.random.default_rng(0)`), și luăm percentilele 2,5 și 97,5 ale mediilor. Intervalul este condiționat de lotul comun `rollout_eval`. Raportăm inclusiv efectul nul sau negativ.

La `u = 3597` raportăm descriptiv toate cele patru celule separat la `N = 5` și `N = 2`, cu valori pe sămânță și medii. În fiecare grup raportăm efectele simple ale filtrării (`S10 − S00`, `S11 − S01`), ale măștii (`S01 − S00`, `S11 − S10`) și interacțiunea `(S11 − S10) − (S01 − S00)`.

## Diagnostice de pornire și repornire

- **Prima pornire.** Pentru fiecare agent care ajunge la `start_delay` în episod, măsurăm timpul de la `start_delay` până la primul tick eligibil cu `u_app.v > 0`.
- **Prima repornire.** După o oprire legitimă la `Z1` sau în spatele liderului, folosim prima oportunitate în care expertul, consultat pe starea curentă, comandă `v >= 0.02 m/s`. Măsurăm timpul de la acel tick până la prima comandă `u_app.v > 0` la acel tick sau ulterior. Consultarea este strict diagnostică și păstrează traiectoriile, comenzile aplicate și starea simulatorului.

Pentru fiecare diagnostic, celulă și grup `N` raportăm numărul de agenți eligibili, fracția eligibililor care pornesc în `<= 1.0 s`, câți rămân blocați la final și valorile `v_cmd`, `u_app.v` și `v_act` la oportunitate și pe fereastra de măsurare disponibilă. Agenții eligibili fără pornire rămân în numitor. Cu numitor zero, fracția este **neevaluabilă**. Raportăm separat fracțiile de episoade cu deadlock, coliziuni și timeout.

## Selecția brațului D1 pentru E1-full (S2-05)

La `N = 5`, `u = 3597`, calculăm media pe cele cinci semințe a câștigului pereche `S_{D1,[3]} − S_{D1,∅}`. Dacă media este **≤ 5,0 pp**, selectăm `D1 + ∅`, pentru parsimonie arhitecturală și păstrarea completă a istoricului `u_{v,t-1}`. Dacă media depășește 5,0 pp, selectăm `D1 + mască [3]`. Aplicăm regula și dacă ambele celule D1 rămân sub 5% succes, caz în care raportul distinge blocajele de primă pornire de cele de repornire.

## Protocol E1-full și evaluarea heldout_n10

Reutilizăm cele cinci rulări `Uniform` ale brațului D1 selectat și adăugăm `Curriculum` și `Anti` × 5 semințe (10 antrenări, 35.970 de actualizări noi). În fiecare dintre cele cinci triplete, Faza 1 parcurge treimile în ordine ușor → mediu → greu pentru `Curriculum`, în ordine inversă pentru `Anti` cu aceeași ordine internă pe treime, și în ordinea `π_u(L)` pentru `Uniform`. Toate regimurile folosesc aceleași inițializări, aceeași mulțime de minibatch-uri (verificată prin `batch_multiset_hash`), aceeași Fază 2 și bugetul comun `U = 3597`, `|L| = 1199`.

Evaluăm în rollout cele 10 checkpoint-uri și politica în memorie imediat după `u = 1199`, înainte de actualizările comune. Pentru `Uniform`, dacă evaluarea de frontieră lipsește, refacem prefixul determinist în memorie și verificăm paritatea cu checkpoint-urile salvate din prefix. Raportăm curbele succes vs. actualizări cu linia expertului și marcajul frontierei. Pentru `Curriculum − Uniform` și `Curriculum − Anti` raportăm diferențele pereche și IC 95% bootstrap percentilă pe aceleași cinci semințe, la `u = 1199` și `u = 3597`, cu aceeași procedură de reeșantionare. Prezentăm rezultatele separat pe `N` și agregat. Așteptarea RQ1 este un avantaj al curriculumului la frontieră, apoi măsurăm cât persistă la endpoint, inclusiv dacă efectul este nul sau negativ.

Pentru E2 evaluăm informativ la endpoint pe scenariile admise `heldout_n10`, cu același lot pentru toate cele 15 politici și referința expertului. Consemnăm separat orice aplicare a scării de tăieri din planul C2, inclusiv reducerea evaluărilor intermediare sau a lotului E2.

## Transfer E3 și contractul ONNX

Pentru eventualul transfer în E3, shard-urile, `talos_core`, `obs_builder` și `/talos/obs` furnizează în continuare vectorul brut `obs56-v1`, cu aceiași 56 de indici și aceleași unități. Înglobăm statisticile `z`-score și masca selectată exclusiv în preprocesarea modelului și a wrapperului ONNX, în această ordine. Exportul urmează MODEL-1 (opset 17 și paritate `onnxruntime` ≤ `1e-5`).
