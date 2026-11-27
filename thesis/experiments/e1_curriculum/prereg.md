# Pre-înregistrare E1-baseline — ordinea minibatch-urilor și succesul în rollout

## Ipoteză (RQ1)

La același număr de actualizări, anticipăm că agenții antrenați în ordinea crescătoare a dificultății vor reuși mai des în rollout la sfârșitul Fazei 1 decât cei antrenați în ordine aleatoare sau descrescătoare. La finalul Fazei 2 măsurăm cât din diferență persistă după două treceri comune. Singurul factor variat în fiecare triplet este ordinea minibatch-urilor în Faza 1.

## Dataset înghețat și plan de antrenare

Folosim D0 cu `config_sha256 = d6d6cf2362935d1b97dda82fd58be5aa50498dbae447cb4a1aa8466c0f30f8ae`. Setul `train` cuprinde 649 de episoade și 327 069 de cadre. În manifest, treimile distribuției dificultății au `std(C) = 0.09508 / 0.06034 / 0.05861`, în ordine crescătoare a dificultății.

Pentru planul CUR-1 sortăm episoadele după `(C, ep_id)` și alegem două limite între episoade care echilibrează numărul de cadre pe treime. Amestecăm cadrele în fiecare treime și formăm minibatch-uri întregi de `B = 256`. Resturile însumează `dropped_frames = 413`. Lista rezultată, `L`, conține 1276 de minibatch-uri.

| Regim | Faza 1, actualizările 1–1276 |
| --- | --- |
| Curriculum | easy → medium → hard |
| Uniform | permutarea globală `π_u(L)` |
| Anti | hard → medium → easy, cu ordinea internă a fiecărei treimi păstrată |

În Faza 2, fiecare regim parcurge aceeași permutare `π_c(L)` de `E_c = 2` ori. Pentru aceste 2552 de actualizări, secvența de minibatch-uri este identică octet cu octet în interiorul tripletului. Verificăm egalitatea `batch_multiset_hash` pe întregul plan între cele trei regimuri ale fiecărei semințe și bugetul fix `U = (1 + E_c) × |L| = 3828`.

## Model și optimizare (MODEL-1)

Toate regimurile folosesc `PolicyNet`, MLP cu arhitectura 56 → 128 → 64 → 2 și 15 682 de parametri. Aplicăm observației normalizarea z-score din `norm.json`, calculată pe `train`. Straturile ascunse folosesc ReLU, iar ieșirile pentru viteză și bracaj folosesc sigmoid și, respectiv, tanh. Minimizăm MSE pe țintele expertului `(v/0.50, δ/0.4614)` cu `AdamW(lr=1e-3, weight_decay=1e-4)`. Antrenarea este deterministă pe CPU și se încheie după 3828 de actualizări, fără early stopping.

## Semințe și checkpoint-uri

Fixăm trei triplete, cu `s ∈ {0, 1, 2}`. Pentru fiecare `s`, cele trei regimuri pornesc din aceleași greutăți inițiale (`init_seed = s`) și folosesc planul CUR-1 generat cu `batch_seed = s`. Rezultă 9 antrenări. Salvăm exact 10 checkpoint-uri per rulare, după actualizările indicate mai jos.

```text
checkpoint_updates = (383, 766, 1148, 1531, 1914, 2297, 2680, 3062, 3445, 3828)
```

Imediat după `u = 1276` și înainte de prima actualizare comună, evaluăm politica în memorie pe același lot de episoade. Reluăm antrenarea cu starea optimizatorului și secvența de minibatch-uri păstrate. Această măsurare separată furnizează contrastul de frontieră fără salvarea unui checkpoint suplimentar.

## Episoade și protocol de rollout

Evaluăm în buclă închisă pe `rollout_eval` (`9_000_000 + i`), spațiu disjunct de `train`, `val`, `test` și `heldout_n10`. Din cele 100 de episoade admise per evaluare, 50 au `N = 2` și 50 au `N = 5`. Începând cu `i = 0`, folosim indicii pari în ordine crescătoare pentru doi agenți și indicii impari pentru cinci. Reținem primele 50 de scenarii admise de generator în fiecare grup înaintea evaluării politicilor. Un eșec al politicii rămâne în numitor.

Folosim aceeași listă de perechi (N, sămânță) pentru toate tripletele, regimurile, checkpoint-urile, evaluarea de frontieră și baseline-ul expert. Politica controlează toți cei N agenți pe dinamica VEH-1, cu observații din `talos_core::build_obs56`, `NominalArbiter` și `GeometricPriority`. Expertul parcurge o singură dată aceleași scenarii, în aceleași condiții.

## Metrică primară și metrici secundare

**Succesul în rollout** este fracția episoadelor admise în care toți cei N agenți trec linia de sosire fără coliziune până la `T_max(N) = 30 + 9 × N` secunde. Pentru fiecare regim, sămânță și evaluare raportăm succesul separat la N = 2 și N = 5 (numitor 50 fiecare) și agregat (numitor 100). Graficul `success_vs_updates` prezintă succesul în funcție de numărul de actualizări, cu linia de referință a expertului și marcaj vertical explicit la sfârșitul Fazei 1 (`u = 1276`).

Raportăm fracțiile de episoade cu coliziune, deadlock (toți agenții rămași sub pragul de viteză timp de 10 s) și timeout. Pe episoadele încheiate cu succes de ambele politici, raportăm media raportului dintre timpul ultimului agent la sosire și timpul corespunzător al expertului pe aceeași sămânță, împreună cu numărul de perechi eligibile. La `u = 1276` și `u = 3828` calculăm, în puncte procentuale, diferențele de succes Curriculum − Uniform și Curriculum − Anti în fiecare triplet, separat pe N și agregat.

## Interpretare și decizie

Regula înghețată este „baseline descriptiv pentru livrabilul din 5 dec (medie + interval `[min, max]` pe cele 3 semințe), fără afirmații de semnificație statistică / teste de ipoteză”. Aplicăm rezumatul atât curbelor, cât și diferențelor pereche. Raportăm și un efect nul sau de sens opus. Afirmațiile inferențiale și IC 95% bootstrap sunt rezervate pentru E1-full, cu 5 triplete în C2–C4, inclusiv în cazul unui efect nul.

Pentru poarta G-BC folosim la N = 5 succesul BC al referinței Uniform la 3828 de actualizări, mediat pe semințe, și succesul expertului pe aceleași episoade. Dacă `BC_succes / expert_succes ≥ 0.8`, verdictul este `DAgger: CUT`. Sub 0.8, verdictul este `DAgger: PARKED-E1`. Dacă expertul are succes zero, raportul este nedefinit și poarta se consemnează ca neevaluabilă.

Treapta #4 din scara de tăieri C1 se aplică doar dacă se ajunge la ea cu `BI < 0` (capacitatea rămasă sub necesarul căii critice). Atunci reducem de la 3 la 2 triplete (s = 0, 1) și de la 100 la 60 de episoade (primele 30 admise per N). Raportăm explicit reducerea și calculăm media și extremele pe cele două semințe păstrate.

## Buget de calcul

Pe CPU Apple Silicon, cele 9 rulări însumează 34 452 de actualizări a câte 256 de exemple. Pentru planificare presupunem 1–5 ms/actualizare, adică aproximativ 0,6–2,9 minute de optimizare. Alocăm 5–15 minute cu încărcarea D0, pregătirea planurilor și scrierea checkpoint-urilor.

Evaluarea celor 90 de checkpoint-uri necesită 9000 de episoade. Se adaugă 900 pentru frontiera de fază și 100 pentru expert, în total 10 000. Distribuim episoadele pe 4 procese CPU cu câte un fir de calcul. La un cost presupus de 0,5–2 secunde/episod pe proces, evaluarea ar dura aproximativ 21–83 de minute la distribuție echilibrată. Rezervăm în total 30–120 de minute de timp real, inclusiv pornirea proceselor și agregarea. Aceste durate sunt estimări de planificare, dependente de viteza simulatorului.
