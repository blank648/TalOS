# C3-01 · Diagnosticul primei abateri de admisibilitate

Pentru discuția cu Prof. dr. Radu Tudor Ionescu.

Din 500 de episoade, 106 au avut o abatere de admisibilitate. În 89 dintre ele, singura condiție încălcată a fost vizibilitatea reperului. În 101 dintre cele 106 episoade, toți cei cinci roboți au terminat traseul fără contact.

## Reproducerea rezultatelor E1-v2

Am rulat în sim2d cele 50 de scenarii ordonate din lotul înghețat CCR-05, `rollout_eval`, N=5, pentru fiecare dintre cele 10 politici. Checkpoint-urile sunt cele de la actualizarea 3603 din `runs/e1_v2/training.json`. Politicile au folosit normalizarea D2/train și masca [3], fără zgomot DART. Simularea a continuat după prima abatere.

Fiecare celulă de mai jos reprezintă o rată din 50 de episoade. Toate cele 20 de rate coincid exact cu valorile `by_n["5"]` din `results/e1_v2/summary.json`. Pentru fiecare dintre cele 500 de perechi politică–scenariu coincid și indicatorii individuali de succes fizic și abatere, precum și tipul primului contact.

| Sămânța politicii | Uniform · succes | Uniform · abatere | Curriculum · succes | Curriculum · abatere |
|---:|---:|---:|---:|---:|
| 0 | 94% | 20% | 82% | 24% |
| 1 | 78% | 26% | 76% | 18% |
| 2 | 84% | 18% | 86% | 26% |
| 3 | 90% | 24% | 88% | 24% |
| 4 | 94% | 20% | 88% | 12% |
| **Total pe regim** | **88,0%** | **21,6%** | **84,0%** | **20,8%** |

## Cauza și poziția primului contact în timp

Unitatea este episodul. Pentru fiecare episod cu abatere am clasificat prima înregistrare `EpisodeResult.admission_failure`. Primele trei rânduri împart episoadele după cauză, iar ultimele patru după momentul primului contact fizic din întregul episod.

| Clasificare | Uniform (54) | Curriculum (52) | Total (106) |
|---|---:|---:|---:|
| Numai reper invizibil | 46 | 43 | 89 |
| Numai vecini lipsă | 8 | 9 | 17 |
| Ambele condiții | 0 | 0 | 0 |
| Contact înainte de abatere | 0 | 1 | 1 |
| Contact la același tick | 0 | 0 | 0 |
| Contact după abatere | 3 | 1 | 4 |
| Fără contact, succes fizic | 51 | 50 | 101 |

## Când și unde apare abaterea

Pentru N=5, orizontul maxim este de 75 s, adică 3 750 de tick-uri a câte 20 ms. Fracția temporală folosește tick-ul abaterii, numerotat de la zero, împărțit la 3 750. Treimile au limitele la tick-urile 1 250 și 2 500, incluse în intervalul care începe acolo.

| Măsură | Uniform | Curriculum | Total |
|---|---:|---:|---:|
| Tick minim / median / maxim | 409 / 595,5 / 1 668 | 407 / 542,5 / 2 160 | 407 / 547,5 / 2 160 |
| Procent din orizont, minim / median / maxim | 10,91 / 15,88 / 44,48 | 10,85 / 14,47 / 57,60 | 10,85 / 14,60 / 57,60 |
| Prima / a doua / ultima treime, episoade | 49 / 5 / 0 | 47 / 5 / 0 | 96 / 10 / 0 |
| Agentul cu abatere intersectează zona centrală Z1 la acel tick | 0 | 0 | 0 |

## Vecinii lipsă

În 89 de episoade, `len(missing_heads)` a fost 0. În celelalte 17 a fost 1. Am măsurat geometria la `scan_tick`, fiindcă simulatorul păstrează observația între două scanări. Pentru ocluzie am verificat dacă amprenta unui al treilea robot intersecta segmentul de la LiDAR la centrul șasiului vecinului lipsă. Roboții imobilizați prin coliziune rămân în scenă.

| Măsură pentru vecinii lipsă | Uniform | Curriculum | Total |
|---|---:|---:|---:|
| Vecini lipsă | 8 | 9 | 17 |
| Segment blocat de un al treilea robot | 0 | 0 | 0 |
| Distanță între centre peste limita de 6 m | 0 | 0 | 0 |
| Interval observat al distanțelor (m) | 3,69–3,86 | 2,67–3,80 | 2,67–3,86 |

Admisibilitatea testează apartenența vecinului la lista V2V furnizată de `select_neighbors`. Cei 17 vecini erau în rază și aveau segmentul liber, dar lipseau din lista selectată. Selectorul aplică filtre de bandă și de poziție în coloană și păstrează cel mult trei candidați. Diagnosticul nu distinge contribuția fiecărei reguli de selecție și nu atribuie o cauză optică pierderii reperului.

**Concluzie.** În acest lot, pierderea vizibilității reperului explică 84,0% din primele abateri (89/106). Abaterile apar predominant în prima treime a orizontului (96/106), iar în momentul constatării agentul evaluat se află în afara zonei centrale în toate cele 106 cazuri. Doar patru episoade au primul contact ulterior abaterii. Cele 101 de succese fizice fără contact arată cât de des politicile termină traseul chiar și atunci când încalcă o condiție de admisibilitate.
