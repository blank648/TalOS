# CCR-05 · Preregistrare D2, E1-v2 și E2

Aprobat de Adrian (PM) pe 2026-12-04. Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu. Spike-ul pe `val` din `639159c` este exploratoriu. Ipoteza RQ1 este că ordinea crescătoare a dificultății îmbunătățește succesul fizic la frontiera Fazei 1.

## D2/train și admiterea

| N | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Episoade acceptate | 350 | 120 | 84 | 49 | 46 |

Parcurgem N în ordine crescătoare. În fiecare grup încercăm întâi semințele D0/train în ordinea din inventarul D0. Rezervăm de la început toate ID-urile D0/train. După epuizarea grupului, acoperim deficitul cu ID-uri train nefolosite, unice global, în ordinea crescătoare a indicelui de split, sărind atât ID-urile rezervate cât și toate încercările anterioare. Determinăm fiecare ID prin `seed_for_split("train", i)`. Pentru eligibilitatea nominală aplicăm aceeași admitere ca în D0 prin `run_admitted_episode`, cu `max_attempts=1` pe candidat, astfel încât un refuz să nu consume implicit o altă sămânță.

Pentru fiecare episod nominal eligibil inițializăm un `DartExpert` nou și colectăm pe același scenariu. Acceptăm traiectoria perturbată numai dacă este admisă și fără coliziune. Publicăm per N toate încercările în ordine, ID-ul și originea, decizia nominală, decizia la colectare și motivul fiecărei respingeri. Păstrăm metadatele nominale separat de metadatele colecției perturbate. Dacă intervalul train se epuizează înaintea cotelor, generarea eșuează explicit.

## DART, DATA-1 și selectorul D1

Perturbăm bracajul cu zgomot gaussian centrat, σδ = 0,08 rad, constant pe ferestre de 10 tick-uri. În D2, eticheta `act` este comanda curată a expertului pe starea vizitată. Aceasta este abaterea de la DATA-1. La tick-ul curent, `obs56[4]` conține bracajul efectiv aplicat la tick-ul anterior, după zgomot și saturație. La evaluare politica rulează fără zgomot DART.

Păstrăm faza D1 de eșantionare per episod și agent și aplicăm selectorul inclusiv `tick · dt ≥ start_delay[agent]` tuturor câmpurilor. Emitem `obs56, act, scan360, nbrs_all, ep_id, agent_id, tick, C` aliniate după aceeași cheie (ep_id, agent_id, tick). Recalculăm n_frames după filtrare.

## Normalizare și mască

Calculăm statisticile z-score exclusiv pe D2/train. După normalizare aplicăm exclusiv masca [3], `z[...,3]=0`. Folosim aceeași ordine la antrenare, în politica încărcată din checkpoint și în wrapperul ONNX. Intrarea v̂x = obs56[0] rămâne activă.

## CUR-1 și buget

Folosim `C = score_difficulty(scenario)`, componenta C a scorului nominal. Pentru fiecare sămânță D0 verificăm identitatea cu D0 a componentelor și a scorului nominal, inclusiv d_min_nom. Sortăm episoadele după `(C, ep_id)` și echilibrăm cele trei treimi după `n_frames` din D2, cu limite între episoade conform CUR-1.

Cu B = 256, amestecăm cadrele fiecărei treimi cu batch_seed. |L| este suma numerelor de minibatch-uri întregi din cele trei treimi D2. Eliminăm și raportăm restul fiecărei treimi. U = 3|L|. Faza 1 parcurge fiecare minibatch o dată. Curriculum parcurge treimile ușor → mediu → greu, Anti în ordine inversă cu aceeași ordine internă, iar Uniform folosește o permutare globală. Faza 2 parcurge exact de două ori aceeași permutare comună completă a lui L. Cele 256·U poziții consumate respectă aceste trei treceri, fără completare de actualizări și fără alte repetări de minibatch-uri. În fiecare triplet verificăm secvența comună și egalitatea batch_multiset_hash pe planul consumat.

## Loturile înghețate

[ccr05_scenarios.json](ccr05_scenarios.json) este „benchmark istoric comun, reutilizat identic din CCR-04”. SHA-256 al fișierului este `b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224`. Manifestul conține listele în ordinea de rulare, semnătura originală și SHA-256 al fiecărei surse istorice. Indicele de split este seed − split_seed_base. Hash-ul unei liste acoperă tabloul JSON compact de semințe în ordine, în UTF-8, fără spații sau newline final.

| Split | N | Scenarii | SHA-256 al listei |
|---|---:|---:|---|
| rollout_eval | 2 | 50 | f0a724ff0629e84701416f1c79899d61545b09edcbd5389ad1c20126a1f6fe16 |
| rollout_eval | 5 | 50 | 94efa9e1436c09ac1618484e5884be82816a4dc470270131cae70fc4fc0a4386 |
| heldout_n10 | 10 | 80 | dacd00c5f9aaaa57719ce48f1643717b2df0f0e4814162fa59f04ec4e70f219f |

05-04 citește listele prin check_ccr05_prereg și le transmite direct evaluatorului. Pentru expert și fiecare politică se consemnează în ordine identificatorii efectiv evaluați și proveniența intrării. Se interzic reapelarea selectorului, substituirea și recalcularea loturilor.

## E1-v2 și E2

Antrenăm Curriculum, Uniform și Anti pentru s ∈ {0, 1, 2, 3, 4}. În fiecare triplet folosim același manifest D2, aceeași inițializare MODEL-1 și init_seed = batch_seed = s. Evaluăm expertul și cele 15 politici pe lotul comun rollout_eval (50 la N=2 și 50 la N=5). Măsurăm politica la frontiera u=|L|, înaintea primei actualizări comune, și la checkpoint-urile round(kU/10), pentru k=1…10, cu rotunjirea Python.

La E2 evaluăm expertul și toate cele 15 politici pe aceleași 80 de scenarii heldout_n10 la N=10. Folosim exclusiv endpoint-ul u=3|L|, fără selecție de model.

## Metrici

Metrica primară este succesul fizic. Toți agenții trebuie să treacă linia de sosire fără coliziune până la T_max(N) = 30 + 9N secunde. Numitorul este fixat prin admiterea expertului pentru fiecare lot. Fiecare încercare a politicii rămâne în numitor, inclusiv când încalcă admisibilitatea.

Raportăm secundar admissibility_violation și succes ∧ admisibil. Clasificăm primul contact ca perete, robot–robot sau simultan când ambele tipuri apar la primul tick cu contact. Raportăm separat deadlock și timeout. Timpul normalizat este media rapoartelor timp politică / timp expert până la ultima sosire pe scenariile cu succes fizic pentru ambele politici. Publicăm numărul de perechi eligibile și marcăm timpul neevaluabil pentru zero perechi.

## Contrastul primar RQ1

Contrastul primar unic este Curriculum − Uniform, în puncte procentuale, la N=5 și u=|L|. Publicăm cele cinci diferențe pereche în ordinea semințelor și media lor. Pentru IC 95% bootstrap percentilă reeșantionăm cu înlocuire cinci indici de sămânță la fiecare dintre cele 10.000 de replicări, cu numpy.random.default_rng(0) (rng=0). Folosim percentilele 2,5 și 97,5 ale mediilor. Verdictul este avantaj dacă limita inferioară > 0, dezavantaj dacă limita superioară < 0 și neconcludent în toate celelalte cazuri. Restul analizelor sunt secundare.

## Poarta G-BC și precedența

La N=5 și u=3|L| împărțim succesul fizic Uniform mediat pe cele cinci semințe la succesul expertului pe aceleași 50 de scenarii. Raport ≥ 0,80 → `DAgger: CUT`. Sub prag → `PARKED-E1`. Pentru expert cu succes zero, poarta este neevaluabilă. Un rezultat negativ închide DoD-ul.

Commitul A îngheață împreună preregistrarea și listele. Fiecare rulare oficială consemnează SHA-ul commitului de execuție, SHA-ul A și SHA-256 pentru preregistrare și liste. Generatorul 05-02 verifică precedența și absența artefactelor oficiale înainte de prima scriere. Destinațiile oficiale sunt data/d2, runs/e1_v2 și results/e1_v2, relative la thesis.
