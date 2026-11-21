# Propunere de arhitectură — Sistemul **TalOS** (Lucrare de licență 2027)

**Coordonarea descentralizată a unei flote de roboți Ackermann: politică învățată prin curriculum, distilată pentru NXP i.MX95 și calibrată rezidual sim-to-real**

**Student:** Adrian Diaconescu (CTI, anul IV, FMI UB) · **Coordonator:** Prof. dr. Radu Tudor Ionescu
**Integrare hardware / ROS 2:** drd. Andrei Dumitriu (*Sisteme Autonome*) · **Versiune:** v0.3.3 (post-Red-Team, audit hardware & CCR-01 civil/task assignment), 21 nov 2026

---

## 0. Rezumat

O flotă de 5–10 roboți Ackermann (simulați, plus un robot fizic) trebuie să navigheze spre ținte fără coliziuni, folosind doar observații locale. **Scenariu civil operațional:** într-un exercițiu industrial de răspuns la incident (hală de sortare/depozit, înaintea repornirii unei linii), dispeceratul emite în valuri **bonuri de verificare a accesului la posturi fixe**; o vizită reușește când robotul desemnat traversează fără coliziune linia terminală a postului, împărțind intersecția cu ceilalți agenți. Propun sistemul **TalOS**, bazat pe o **arhitectură modulară (ML-1)** cu trei componente învățate sau verificate, fiecare testabilă separat:

1. **PolicyNet:** politică de navigație învățată prin imitație dintr-un expert algoritmic, cu **curriculum la nivel de date** (Sem. 1), apoi **distilată** într-un model mic pentru i.MX95 (Sem. 2).
2. **ResidualOdomNet:** un „encoder virtual” care estimează viteza reală a robotului din comenzile DAC și IMU-ul BNO055, calibrat *few-shot* pe robotul fizic (Sem. 2).
3. **Safety Shield (AEGIS):** protocol de rezervare a zonelor de conflict cu lease-uri, verificat formal în TLA+ (componentă secundară, în ablație).

## 1. Întrebări de cercetare

| # | Întrebare | Semestru |
|---|---|---|
| **RQ1** | Un curriculum pe dificultatea episoadelor (număr de agenți, proximitate, zgomot de actuare) îmbunătățește convergența și rata de succes a unei politici multi-agent învățate prin imitație, față de antrenarea uniformă și față de anti-curriculum, **la același număr de actualizări de gradient**? | 1 |
| **RQ2** | Cât din performanța unui model mare (Teacher) se păstrează după distilare într-un model de ~16k parametri care rulează în timp real pe i.MX95? | 2 |
| **RQ3** | Cu câte trasee reale (K ∈ {5, 10, 20}) poate un adaptor rezidual să corecteze eroarea de viteză a unui robot fără encodere pe roți, față de modelul cinematic nominal? | 2 |
| RQ4 *(secundar)* | Care e compromisul coliziuni vs. timp de traversare când politica învățată rulează sub un Safety Shield verificat formal? | 2 |

## 2. Platformă și constrângeri

| Element | Valoare |
|---|---|
| Robot | Ackermann 1:10 (**BlackZon Slyder 4WD**): ampatament L = 0.180 m fizic (0.179 m SDF), ecartament 0.178 m, δ<sub>max</sub> = 0.4614 rad, v<sub>max</sub> = 0.50 m/s calibrat |
| Calcul | NXP FRDM-i.MX95, ROS 2 Humble în container (`remus03/imx95-ros2:imx`, FastDDS Unicast) |
| Actuare | DAC 12-bit pe **STM32 Nucleo-L476RG** (`PA4` = direcție, `PA5` = tracțiune; UART 115200 baud, buclă 50 Hz, watchdog 0.35 s), **open-loop, fără encodere pe roți** |
| Senzori | **IMU Adafruit BNO055** (cip Bosch BNO055 pe `I2C1`, mod NDOF: Lab 6 citește accelerație + Euler la 10 Hz via UART; în Sem. 2 se extinde la 50–100 Hz cu `gyro_xyz`, `linear_accel_xyz` și `quaternion` pe `sensor_msgs/Imu`); **LiDAR 2D** (integrare programată în Labs 7+, cu măsurarea extrinsecă față de puntea spate) |
| Flotă | **1 robot fizic + 4–9 agenți virtuali** (Mixed-Reality), 5–10 agenți în simulare pură |
| Ground-truth | **Principal:** odometrie din LiDAR-ul de pe mașină (`rf2o_laser_odometry` / `slam_toolbox` scan matching pe trasee de calibrare); **Secundar:** cameră overhead + AprilTag (dacă e disponibilă în laborator) |

**Consecință de design:** În modul NDOF, driverul `BNO055.c` expune orientarea (cuaternion), $\omega_z$ și accelerația liniară fără gravitație (de activat în bridge-ul ROS 2 din Sem. 2). Fără encodere pe roți, singurele mărimi neobservabile direct sunt **viteza longitudinală v<sub>x</sub> și derapajul lateral v<sub>y</sub>**, estimate de `ResidualOdomNet`.

## 3. Arhitectura de sistem (ML-1, modulară)

```mermaid
flowchart LR
    subgraph OFF["Offline: simulare (Sem. 1 → Sem. 2)"]
        EXP["Expert Pure Pursuit + cedare geometrică"] --> DS["Dataset episoade + scor de dificultate"]
        DS --> CUR["Curriculum scheduler"]
        CUR --> T["Teacher PolicyNet (mare)"]
        T -->|"distilare"| S["Student PolicyNet (~16k param.)"]
    end
    subgraph ON["Online: ROS 2 pe i.MX95"]
        IMU["BNO055"] --> ODO["ResidualOdomNet"]
        CMD["Istoric comenzi aplicate (post-shield)"] --> ODO
        ODO -->|"v̂x, v̂y"| OBS["Constructor unic de observații o_t"]
        LID["LiDAR fizic ⊕ contururi virtuale"] --> OBS
        NB["Vecini (V2V / sim)"] --> OBS
        GOAL["Țintă"] --> OBS
        OBS --> SP["Student PolicyNet"]
        SP --> SH["Safety Shield (AEGIS / TLA+)"]
        SH --> ACT["DAC / STM32"]
    end
    S -.->|"deploy"| SP
```

**Interfața care face decuplarea posibilă:** PolicyNet consumă **starea estimată** (v̂<sub>x</sub>, v̂<sub>y</sub>, ω<sub>z</sub>), nu senzori bruți. În simulare, starea vine din simulator (cu zgomot). Pe robot, vine din ResidualOdomNet. Navigația se poate deci antrena și evalua complet în Sem. 1, fără robotul fizic.

| Modul (nod ROS 2) | Intrare | Ieșire | Implementare |
|---|---|---|---|
| `odom_estimator` | `/imu/data` (sensor_msgs/Imu), istoric comenzi aplicate | v̂<sub>x</sub>, v̂<sub>y</sub> | C++20 + inferență model exportat |
| `obs_builder` | scan LiDAR, poziție scan matching, vecini, țintă, v̂ | o<sub>t</sub> ∈ ℝ<sup>56</sup> | C++20 (același cod în sim și pe robot) |
| `policy_node` | o<sub>t</sub> | u<sub>t</sub> = (v<sub>cmd</sub>, δ<sub>cmd</sub>) | C++20 + inferență |
| `safety_shield` | u<sub>t</sub>, cereri de lease, poziție | u<sub>t</sub> acceptat sau oprire la linia de oprire | C++20, nucleu `ReservationManager` (proiect **AEGIS** / ICLP) |
| `sim_bridge` | poziția robotului real | vecini virtuali + contururi pentru raycast | ROS 2 (Mixed-Reality) |

### 3.1 Constructor unic de observații (Mixed-Reality)
- La timpul scanării, ținta și vecinii se exprimă în reperul șasiului; în cele 3 sloturi V2V se păstrează **cei mai apropiați 3 vecini relevanți pentru conflict** (aflați în apropiere sau în zona de conflict — ignorând roboții care au ieșit deja din intersecție; ID doar pentru egalități).
- Pe fiecare rază: **distanța = min(rază fizică, raycast până la contururile agenților virtuali)**, înainte de reducerea la 36 de sectoare — astfel un al 4-lea vecin virtual rămâne vizibil în LiDAR, ca în simulare.
- Poziția pentru aliniere și pentru arbitrul de coliziuni din E5 vine **din scan matching pe harta statică, în toate brațele E5**; la comutarea rezidualului se schimbă doar viteza furnizată politicii.
- Câmpurile de comandă anterioară și istoricul DAC conțin **comanda efectiv aplicată după Safety Shield (AEGIS)**.
- Test de acceptanță: replay al unei scene cu 4 vecini (unul ascuns după un perete) produce identic distanța la perete și cele 3 sloturi.

## 4. Componentele de învățare

### 4.1 Observații și acțiuni

| Bloc | Dimensiune | Conținut |
|---|---|---|
| Stare proprie | 5 | v̂<sub>x</sub>, v̂<sub>y</sub>, ω<sub>z</sub>, u<sub>v,t−1</sub>, u<sub>δ,t−1</sub> (comandă aplicată post-shield) |
| Țintă (în reperul robotului) | 3 | Δx, Δy, Δθ |
| LiDAR decimat | 36 | distanța minimă pe sectoare de 10° (fizic ⊕ virtual) |
| Vecini (cei mai apropiați 3 relevanți) | 12 | Δx, Δy, Δv<sub>x</sub>, Δv<sub>y</sub> (zero-padding) |
| **Total o<sub>t</sub>** | **56** | Acțiune: u<sub>t</sub> = (v<sub>cmd</sub>, δ<sub>cmd</sub>) |

### 4.2 Expert și date (Sem. 1)
- **Expert (fixat):** **Pure Pursuit pe trasee prestabilite, cu bracaj limitat și cedare de trecere determinată geometric fără cicluri**. Intersecția include un **reper geometric asimetric** vizibil în cele 36 de sectoare LiDAR care numerotează intrările în sens orar (rang 1…4); dintre capetele de coloană ajunse la apropiere, trece exclusiv cel de pe intrarea cu rang minim (pe aceeași bandă, primul în sensul de mers). Nicio decizie nu depinde de ID-uri invizibile politicii și nu apar cicluri la 3–4 agenți simultani. ORCA este eliminat.
- **Aliniere expert – Safety Shield (AEGIS):** demonstrațiile se generează cu un **arbitru nominal sincron** în simulator care acordă zona câștigătorului geometric de mai sus; expertul frânează suficient de devreme încât să oprească la **exact aceeași linie de oprire din amonte ca AEGIS în E5**, păstrează zona până la ieșirea completă a spatelui șasiului și înregistrează **comanda efectiv aplicată** ca etichetă BC. Expertul rulează prin același integrator Ackermann ca politica; se raportează succesul, coliziunile și expirările de timp ale expertului pe aceleași scenarii ca ale studentului.
- **Învățare:** *Behavioral Cloning* (regresie supervizată, MSE pe u<sub>t</sub>). Pe 5 decembrie se livrează și un **rollout autonom al BC pe semințe rezervate**. Dacă erorile se acumulează (*covariate shift*), se adaugă **o singură rundă DAgger** (reetichetare de către expert pe stările vizitate de o politică BC pilot), împărțită identic între cele trei regimuri din E1 (tăiată prima dacă sesiunea din ian–feb comprimă bugetul de timp).
- **Alocarea bonurilor pe valuri (ablație complementară `TASK-1`, post-15 dec):** pentru a evalua separat conflictele de alocare fără a altera protocoalele `E1–E5`, un adaptor de nivel de misiune (`C3/C4`) compară pe aceleași valuri de bonuri și cu `PolicyNet` înghețat trei reguli de decizie și recompensă: **Global ($G$)**, **Particular Greedy ($P_i$, 1 & 2 runde)** și **Mixt cu rotație lexicografică ($R_i$)**, măsurând `% idle evitabil` ($I$), `% conflicte de intenție` ($Q$), acoperirea $D/M$ și makespan-ul.

### 4.3 Curriculum la nivel de date (Sem. 1) — RQ1
- **Scor de dificultate per episod, mărginit în [0, 1]**, calculat în generator pe traseele nominale (fără cedare):
  - proximitate: S<sub>prox</sub>(e) = max(0, 1 − d<sub>min</sub><sup>nom</sup>(e) / d<sub>ref</sub>), cu d<sub>ref</sub> = o lungime de șasiu și S<sub>prox</sub> = 0 pentru agent solo;
  - densitate: S<sub>N</sub>(e) = (N − 1) / (N<sub>max</sub> − 1);
  - perturbare: S<sub>σ</sub>(e) = σ<sub>drift</sub> / σ<sub>max</sub>;
  - **C(e) = (S<sub>prox</sub> + S<sub>N</sub> + S<sub>σ</sub>) / 3** (ponderi egale, ajustabile ca ablație).
- **Separare episoade înainte de eșantionarea cadrelor** (train / val / test); pentru E2, toate episoadele cu N = 10 rămân în afara antrenării și selecției modelului.
- **Protocol de comparație corect:** o listă fixă de minibatch-uri, grupată pe treimi de dificultate, parcursă ușor → greu (curriculum), greu → ușor (anti-curriculum) sau amestecat (uniform), urmată de o etapă comună identic amestecată. **Aceeași inițializare și același număr total de actualizări** pentru fiecare triplet de rulări.
- **Graficul de pe 5 decembrie:** succes în rollout în funcție de numărul de actualizări.

### 4.4 Distilare (Sem. 2) — RQ2
- **Teacher 1a (propus):** model mare (~0.5–1M parametri, ex. Transformer peste toți cei N vecini și toate cele 360 de raze LiDAR), antrenat cu curriculumul de la 4.3.
- **Teacher 1b (control):** aceeași familie și capacitate comparabilă, pe **aceleași 56 de intrări** ca Studentul.
- **Student:** MLP 56 → 128 → 64 → 2 (~16k parametri), distilat **separat din 1a și din 1b** (S←1a, S←1b) cu același α, normalizare, inițializare, batch-uri și număr de actualizări.
- **Loss:** L = α·MSE(u<sub>S</sub>, u<sub>T</sub>) + (1 − α)·MSE(u<sub>S</sub>, u<sub>expert</sub>).
- **Interpretare:** S←1a vs. S←1b = câștigul observațiilor privilegiate transferat studentului; S←1b vs. Student BC direct = efectul supervizării de către profesor la observație fixă.
- **Justificarea distilării:** latență p50/p99 la batch 1 pe același backend i.MX95 (preprocesarea raportată separat) și memorie, Teacher vs. Student.

### 4.5 ResidualOdomNet — „encoder virtual” (Sem. 2) — RQ3
- **Intrare:** fereastră cauzală de H = 10 pași (200 ms la 50 Hz) cu [u<sub>v</sub>, u<sub>δ</sub>, a<sub>x</sub>, a<sub>y</sub>, ω<sub>z</sub>] → 50 de valori.
- **Ieșire:** reziduul Δv = v<sub>real</sub> − v<sub>nominal</sub>(u), deci v̂ = v<sub>nominal</sub>(u) + Δv̂.
- **Modele comparate:** model cinematic nominal · Ridge pe aceeași fereastră · MLP mic (50 → 64 → 32 → 2, ~5k parametri). Dacă MLP-ul nu depășește Ridge pe traseele rezervate, brațul cu rezidual din E5 folosește Ridge.
- **Referința de viteză (LiDAR), corectată:**
  1. Se verifică reperul publicat de odometrie; dacă pozițiile descriu senzorul, se aplică **extrinseca rigidă LiDAR–șasiu** înainte de diferențiere (elimină componenta laterală falsă ω<sub>z</sub>·x<sub>offset</sub> din viraje).
  2. **Fără interpolare la 50–100 Hz:** loss-ul compară deplasarea LiDAR dintre două scanări consecutive cu Σ v̂<sub>t</sub>·Δt (rotite în același reper) pe acel interval; același operator pentru toate cele trei modele.
  3. Trasee întregi separate înainte de ferestruire; subseturi de calibrare imbricate K = 5/10/20; repaus, drepte și viraje în ambele sensuri, lângă colțuri vizibile (nu coridoare paralele lungi).
  4. Se raportează fracția de intervale respinse (scanări lipsă / aliniere slabă) și driftul la 10 s. Afirmația susținută: **acord cu odometria LiDAR**, nu precizie absolută.
- **De ce rămâne esențial la rulare:** scan matching-ul LiDAR rulează la ~10 Hz, consumă CPU și se degradează când în jur se mișcă alți roboți; `ResidualOdomNet` operează exclusiv pe BNO055 + comenzi DAC la `50–100 Hz` în `< 1 ms`.

### 4.6 Safety Shield (**AEGIS**) — RQ4 (secundar)
- **Resurse:** mulțime mică de **zone de conflict discrete Z<sub>1</sub>…Z<sub>K</sub>** (K = 2 în modelul TLA+ inițial, maxim 4), achiziție în ordine canonică.
- **Stări separate pe zonă:** `RESERVED` (grant acordat, robotul încă înaintea liniei de oprire) → `OCCUPIED` (robotul a trecut linia) → eliberare **doar la confirmarea ieșirii întregului șasiu**. Un grant expirat se poate retrage numai cât timp intrarea sub el este exclusă; mesajele poartă **generația grantului** pentru a ignora confirmări vechi. Un robot imobilizat în zonă produce blocaj controlat, raportat în E5.
- **Linie de oprire în amonte:** grantul se verifică înaintea unei linii plasate la distanța de oprire măsurată la viteza maximă de test + marjă pentru întârzierea comenzii și eroarea de poziție (robotul e open-loop).
- **Verificare:** în TLA+/TLC — exclusivitatea **ocupării fizice** (nu doar a tabelei de lease-uri), progres condiționat de ieșirea agenților; defectul injectat „eliberează la expirare” produce contraexemplu, apoi rerulare după corecție. Implementare în proiectul opțional ICLP (**AEGIS**, C++20 + Rust sincron cu Loom); nucleul C++20 `ReservationManager` este reutilizat ca nod ROS 2.

## 5. Plan experimental

| Experiment | Condiții comparate | Metrici | Mediu |
|---|---|---|---|
| E1 — Curriculum (RQ1) | Uniform · Curriculum · Anti-curriculum (aceeași inițializare, același nr. de actualizări) | Rată de succes în rollout, rată de coliziune, timp până la țintă (normalizat la expert), succes vs. nr. de actualizări | Sim 2D, N ∈ {2, 5} (+ expert ca referință) |
| E2 — Generalizare | Antrenare pe N ≤ 5, test pe N = 10 (complet ținut deoparte) | Aceleași | Sim 2D |
| E3 — Distilare (RQ2) | Teacher 1a · Teacher 1b · S←1a · S←1b · Student BC direct | Performanță relativă (inclusiv separat pe episoade dense), latență p50/p99, memorie | Sim + i.MX95 |
| E4 — Rezidual (RQ3) | Nominal · Ridge · MLP; K ∈ {0, 5, 10, 20} | Eroare de viteză pe interval de scanare, **separat pe paliere de comandă și tranzitorii**, drift după 10 s; condiții baterie/suprafață ținute deoparte | Robot fizic |
| E5 — Sistem complet | Fără/cu ResidualOdomNet; fără/cu Safety Shield (arbitru unic pe scan matching) | Coliziuni (contur vehicul), intrări cu grant expirat, opriri după pierderea confirmării, deadlock-uri, makespan | Mixed-Reality (1 fizic + N virtuali) |

## 6. Etapizare și livrabile

| Perioadă | Lucru | Livrabil |
|---|---|---|
| 15 – 20 nov 2026 | Specificație PlusCal/TLA+ **AEGIS** (Safety Shield: 2 agenți, 2 zone) — proiect ICLP | **FINALIZAT (`GO formal`, 15 nov):** TLC 663 stări distincte, 0 erori; defectul „eliberează la expirare” reprodus în starea 8 și corectat |
| 21 nov – 5 dec 2026 | Simulator 2D, expert Pure Pursuit + cedare geometrică cu arbitru sincron, generator cu C(e); BC baseline | **Arhitectură aprobată**, expert funcțional, rollout BC autonom, grafic succes vs. actualizări |
| dec 2026 – feb 2027 | BC uniform vs. curriculum (E1, E2); DAgger opțional (tăiat primul dacă sesiunea comprimă bugetul) | Rezultate preliminare RQ1 |
| mar – apr 2027 | Distilare + profilare i.MX95 (E3); ResidualOdomNet cu BNO055 (E4) | Rezultate RQ2, RQ3 |
| mai 2027 | Integrare Mixed-Reality + Safety Shield (E5) | Ablații complete |
| iun 2027 | Redactare licență + workshop paper | Manuscris |
| iul 2027 | Susținere | — |

## 7. Riscuri și planuri de rezervă

| Risc | Plan de rezervă |
|---|---|
| Scenarii dense la N = 10 sau simetrie în intersecție | Reper geometric asimetric vizibil în LiDAR (rang orar 1…4) + filtrare în cele 3 sloturi V2V exclusiv pentru vecinii relevanți conflictului |
| Covariate shift în BC | O rundă DAgger cu expertul pe stările vizitate de politică (tăiată prima dacă sesiunea comprimă calendarul, raportând degradarea BC) |
| Distilarea nu se justifică (Teacher-ul rulează oricum în timp real) | Teacher mai mare / intrări mai bogate, sau raportarea compromisului ca rezultat |
| Odometria LiDAR slab constrânsă (coridoare, viteze mari) | Trasee lângă colțuri vizibile, respingerea intervalelor slab aliniate; opțiune secundară: cameră overhead + AprilTag |
| Ambiguitatea vitezei la palier constant (IMU nu distinge) | Raportare separată paliere vs. tranzitorii; Ridge ca fallback dacă MLP nu câștigă |
| Un singur robot fizic | Variația condițiilor (baterie, suprafață) în locul variației între șasiuri |
| Blocaje hardware în primăvară | Simulare calibrată pe log-uri reale (BNO055 + comenzi) |

## 8. Decizii propuse pentru confirmare

1. **Distilarea — propus `1a` + control `1b`:** Teacher mare cu intrări bogate distilat în Studentul cu 56 de intrări; în E3, Teacher 1b pe aceleași 56 de intrări **și Studentul distilat din 1b (S←1b)**. *(Alternativă: doar `1b`.)*
2. **Curriculum — propus `2a`:** *Data-Level Curriculum* pe scorul mărginit C(e) ∈ [0, 1], comparat la număr egal de actualizări. *(Alternativă `2b`: curriculum la nivel de mediu.)*
3. **Paradigma de învățare — propus `3a`:** *Behavioral Cloning* dintr-un expert Pure Pursuit cu cedare geometrică (+ o rundă DAgger condițională). *(Alternativă `3b`: Multi-Agent RL / PPO.)*
4. **Workshop paper — propus `4a`:** ținta exactă (ICRA / IROS / ECMR 2027) aleasă în februarie 2027, pe baza E1. *(Alternativă `4b`: fixare imediată.)*

## Referințe

1. P. Soviany, R. T. Ionescu, P. Rota, N. Sebe, *Curriculum Learning: A Survey*, IJCV, 2022. [arXiv:2101.10382](https://arxiv.org/abs/2101.10382)
2. E. Ghignone et al., *RLPP: A Residual Method for Zero-Shot Real-World Autonomous Racing on Scaled Platforms*, ICRA 2025. [arXiv:2501.17311](https://arxiv.org/abs/2501.17311)
3. E. Sebastián, T. Duong, N. Atanasov et al., *LEMURS: Learning Distributed Multi-Robot Interactions*, ICRA 2023. [arXiv:2209.09702](https://arxiv.org/abs/2209.09702)
4. D. Chen et al., *Learning by Cheating*, CoRL 2019. [arXiv:1912.12294](https://arxiv.org/abs/1912.12294)
5. S. Ross, G. Gordon, D. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011. [PMLR](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

---

> **Notă:** Analiza alternativelor (ML-1 vs. ML-2, `1a` vs. `1b`, `2a` vs. `2b`, `3a` vs. `3b`, `4a` vs. `4b`, ground-truth LiDAR vs. AprilTag) se află în [ALTERNATIVE_ARHITECTURA.md](ALTERNATIVE_ARHITECTURA.md). Auditurile Red Team și contextul hardware Lab 1–6 care au condus la v0.3.3 sunt în [RED_TEAM_CRITIQUE.md](RED_TEAM_CRITIQUE.md), [RED_TEAM_FOLLOWUP.md](RED_TEAM_FOLLOWUP.md), [RED_TEAM_SCENARIO_REWARD.md](RED_TEAM_SCENARIO_REWARD.md) și [sa_labs/HARDWARE_AND_ROS2_CONTEXT.md](sa_labs/HARDWARE_AND_ROS2_CONTEXT.md).
