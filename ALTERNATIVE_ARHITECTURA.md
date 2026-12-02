# Alternative Arhitecturale & Matrice de Arbitraj — **TalOS** (Licență 2027)

**Document complementar la `PROPUNERE_ARHITECTURA.md` / `.html` (v0.3.1)**  
**Student:** Adrian Diaconescu (CTI, anul IV, FMI UB) · **Coordonator:** Prof. dr. Radu Tudor Ionescu · **Data:** 15 noiembrie 2026

> **Scop:** Rezumat structurat al alternativelor evaluate înainte de a fixa arhitectura **ML-1**. Dacă în discuția de aprobare considerați că una dintre alegerile principale necesită ajustare, mai jos sunt consecințele exacte asupra modelului, implementării și planului experimental (E1–E5).

---

## 1. Arhitectura Generală: ML-1 (Modulară) vs. ML-2 (Temporală Unificată)

| Criteriu | **ML-1 (Propusă) — Modulară / Decuplată** | **ML-2 (Alternativă) — Temporală Unificată (1D-CNN)** |
| :--- | :--- | :--- |
| **Descriere** | Două module independente legate prin starea estimată $(\hat{v}_x, \hat{v}_y, \omega_z)$: `PolicyNet` (MLP 56 → 128 → 64 → 2, Sem. 1) + `ResidualOdomNet` pe fereastră de 10 pași BNO055 + comenzi DAC (Sem. 2). | O singură rețea temporală (`1D-CNN` / TCN, ~35k param.) primește direct tensorul istoric $\mathbf{O}_{t-9:t} \in \mathbb{R}^{10 \times 56}$ (senzori bruți + comenzi + LiDAR + vecini) și scoate $(v, \delta)$. |
| **Avantaje** | • Decuplare totală Sem. 1 / Sem. 2 (navigația nu depinde de șasiul fizic).<br>• Testabilitate și depanare pe bucăți; fallback imediat la model nominal.<br>• `ResidualOdomNet` poate fi validată separat (RMSE viteză). | • Eleganță științifică *end-to-end* (elimină eroarea compusă între estimator și politică).<br>• Învață să anticipeze derapajul înainte ca eroarea de poziție să devină mare. |
| **Dezavantaje** | • Corecția derapajului este reactivă (trece mai întâi prin estimatorul de stare). | • *Black-box*: la o coliziune nu poți separa eroarea de percepție de eroarea de dinamică.<br>• Sensibilă la fluctuația ratei de eșantionare a BNO055 pe i.MX95. |
| **Impact dacă se comută pe alternativă** | — | Dispare experimentul E4 ca estimator de viteză separat; se înlocuiește cu ablație de *Few-Shot Fine-Tuning* (înghețare straturi convoluționale vs. fine-tuning complet) în E5, iar simulatorul din Sem. 1 trebuie să emită istoricul BNO055 sintetic încă din decembrie. |

---

## 2. Decizia 1 — Distilarea: `1a` (Teacher mare + date bogate) vs. `1b` pur (Compresie strictă)

| Criteriu | **1a + control 1b (Propusă)** | **1b pur (Alternativă)** |
| :--- | :--- | :--- |
| **Descriere** | Teacher mare (~0.5–1M param., ex. Transformer peste toate cele 360 de raze LiDAR și toți cei $N$ vecini) distilat în Studentul cu 56 de intrări (~16k param.), plus o linie de control `1b` în E3 (Teacher mare pe aceleași 56 de intrări). | Teacher mare (~0.5–1M param.) și Student mic (~16k param.) primesc **exact același vector** $\mathbf{o}_t \in \mathbb{R}^{56}$; singura diferență este capacitatea rețelei. |
| **Avantaje** | • Teacher-ul exploatează informație privilegiată/completă din simulator.<br>• Justificare dublă pe i.MX95 (latență + memorie/lățime de bandă).<br>• Controlul `1b` din E3 izolează separat efectul compresiei de efectul tăierii observațiilor. | • Aliniere strictă cu definiția clasică a distilării (doar compresie model mare → model mic, fără modificarea spațiului de intrare).<br>• O singură arhitectură de *dataloader* între Teacher și Student. |
| **Dezavantaje** | • O condiție experimentală în plus în E3 (Teacher-1a vs. Teacher-1b vs. Student). | • Risc empiric ca pe un vector mic de 56 de numere un Teacher de 1M param. să nu depășească vizibil Studentul de 16k, reducând câștigul distilării. |
| **Impact dacă se comută pe alternativă** | — | Se simplifică E3 (se elimină varianta cu 360 raze/toți vecinii); Teacher-ul devine un MLP adânc sau ResNet tabular pe $\mathbb{R}^{56}$. |

---

## 3. Decizia 2 — Curriculum Learning: `2a` (Data-Level) vs. `2b` (Environment-Level)

| Criteriu | **2a (Propusă) — Data-Level Curriculum pe $C(e)$** | **2b (Alternativă) — Environment-Level Curriculum ($2 \to 5 \to 10$ agenți)** |
| :--- | :--- | :--- |
| **Descriere** | Un singur dataset complet generat din simulator; fiecare episod primește scorul de dificultate $C(e) = w_1 N_{\text{agenți}} + w_2 d_{\min}^{-1} + w_3 \sigma_{\text{drift}}$, iar `DataLoader`-ul admite progresiv episoadele cu $C(e) \le \tau(k)$. | Antrenare secvențială pe faze de mediu: Faza 1 doar pe simulări cu 2 roboți, Faza 2 pe 5 roboți, Faza 3 pe 10 roboți. |
| **Avantaje** | • Conform cu categoria *Data-Level* (creșterea complexității datelor) din *Soviany, Ionescu et al., IJCV 2022*.<br>• Permite comparație corectă 1-la-1 (Uniform vs. Curriculum vs. Anti-curriculum) pe exact același buget de mostre. | • Foarte intuitiv de prezentat și natural dacă se folosește ulterior și adaptare online a simulatorului. |
| **Dezavantaje** | • Necesită calibrarea ponderilor $w_1, w_2, w_3$ din formula de dificultate. | • Risc de *catastrophic forgetting* pe trasee simple când se trece la Faza 3.<br>• Comparația cu Anti-curriculum ($10 \to 5 \to 2$) este artificială fără *replay buffer*. |
| **Impact dacă se comută pe alternativă** | — | Experimentul E1 se modifică introducând un *replay buffer* minim (~10–20% episoade vechi) în Fazele 2 și 3 și se măsoară retenția pe scenariile simple ($N=2$). |

---

## 4. Decizia 3 — Paradigma de Învățare: `3a` (Imitation Learning) vs. `3b` (MARL)

| Criteriu | **3a (Propusă) — Imitation Learning (Behavioral Cloning / DAgger)** | **3b (Alternativă) — Multi-Agent RL (MAPPO / IPPO)** |
| :--- | :--- | :--- |
| **Descriere** | Un planificator algoritmic clasic (fixat în v0.3: Pure Pursuit + cedare determinată geometric din observația ego; ORCA eliminat după Red Team) generează traiectorii; rețeaua învață prin regresie supervizată (MSE loss) să prezică $(v, \delta)$. | Agenții învață de la zero în simulator prin încercare și eroare, optimizând o funcție de reward (progres spre țintă − penalizare coliziune/control). |
| **Avantaje** | • Convergență rapidă și deterministă (minute pe Mac); grafice de baseline până pe **5 decembrie**.<br>• Pipeline supervizat unitar cu `ResidualOdomNet` din Sem. 2. | • Teoretic, poate descoperi manevre de cooperare pe care expertul geometric nu le generează. |
| **Dezavantaje** | • Performanța politicii este plafonată de calitatea expertului; poate necesita DAgger contra *covariate shift*. | • Instabilitate ridicată pe dinamică non-olonomă (Ackermann) cu 5–10 agenți.<br>• Risc major de neconvergență și depășire a calendarului (dec–feb). |
| **Impact dacă se comută pe alternativă** | — | Dispare necesitatea expertului multi-agent în simulator, dar se introduce buclă de antrenare RL online, *reward shaping* și ablații pe 3–5 *random seeds*; milestone-ul de pe 5 dec devine exclusiv arhitectural + mediu *Gym/PettingZoo* funcțional. |

---

## 5. Decizia 4 — Strategia de Publicare: `4a` (Decizie în Feb 2027) vs. `4b` (Fixare Acum)

| Criteriu | **4a (Propusă) — Alegerea țintei în februarie 2027 după E1** | **4b (Alternativă) — Fixarea imediată în noiembrie** |
| :--- | :--- | :--- |
| **Descriere** | Aprobarea arhitecturii și a planului E1–E5 acum (noiembrie); alegerea concretă a workshop-ului (ICRA / IROS / ECMR 2027) în februarie 2027, pe baza rezultatelor E1. | Alegerea din noiembrie a unui eveniment țintă fix pentru manuscrisul de primăvară. |
| **Avantaje** | • Respectă condiționarea dvs. (decidem pe date reale E1) și sincronizarea cu apelurile de workshop-uri 2027 (publicate iarna). | • Oferă o dată-țintă concretă pentru redactare încă din toamnă. |
| **Dezavantaje** | • Până în februarie nu există un acronim fix asociat lucrării. | • Apelurile și termenele workshop-urilor 2027 nu sunt publicate încă, riscând să țintim un deadline incompatibil cu ritmul experimentelor E3–E5. |
| **Impact dacă se comută pe alternativă** | — | Dacă aveți în grup un workshop recurent recomandat, ancorăm calendarul capitolelor E3–E4 înainte de termenul respectiv. |

---

## 6. Ground-Truth Viteză (Semestrul 2 — E4): Odometrie LiDAR vs. Cameră AprilTag

| Criteriu | **Odometrie LiDAR (Principal)** | **Cameră Overhead + AprilTag (Secundar / Alternativă)** |
| :--- | :--- | :--- |
| **Descriere** | Rularea `rf2o_laser_odometry` / `slam_toolbox` pe scanările LiDAR 2D existente ale robotului pe trasee solo de calibrare lângă pereții laboratorului. | Montarea unei camere deasupra pistei + marker AprilTag pe șasiu, urmărire vizuală OpenCV pentru $(x, y, \theta, v)$ real. |
| **Avantaje** | • Zero hardware suplimentar (folosește LiDAR-ul deja integrat în `Remus03/sa`).<br>• Nicio dependență de trepied, iluminare sau calibrare extrinsecă. | • Precizie milimetrică externă, imună la trafic dinamic în jurul robotului sau la zone fără pereți. |
| **Dezavantaje** | • Frecvență mică (`~10 Hz`), consumă CPU și se degradează când alți roboți se mișcă în câmpul LiDAR (motivul pentru care la rulare folosim `ResidualOdomNet` pe BNO055 la `50–100 Hz`). | • Logistică de laborator (montaj sus, calibrare cameră, disponibil de confirmat în laboratorul de Sisteme Autonome). |
| **Impact dacă se comută pe alternativă** | — | În E4, eticheta $v_{\text{real}}$ provine din *ground-truth* vizual în loc de *scan matching*; protocolul de antrenare `ResidualOdomNet` ($K \in \{5, 10, 20\}$) rămâne identic. |

---

## Addendum v0.3 → v0.3.1 (15 nov 2026) — modificări post-Red-Team

Ajustări adoptate după auditurile din [RED_TEAM_CRITIQUE.md](RED_TEAM_CRITIQUE.md) și [RED_TEAM_FOLLOWUP.md](RED_TEAM_FOLLOWUP.md) (modulul formal de siguranță poartă numele **AEGIS**). Alternativele de mai sus rămân valabile; se schimbă doar detaliile variantei principale:

| # | Componentă | Varianta v0.2 | Varianta v0.3.1 adoptată | Motiv |
| :--- | :--- | :--- | :--- | :--- |
| ① | Safety Shield (**AEGIS**) | Lease cu expirare simplă | `RESERVED → OCCUPIED → eliberare la ieșirea șasiului`, generație grant, linie de oprire în amonte | Expirarea putea autoriza intrarea într-o zonă ocupată fizic |
| ② | Expert | ORCA adaptat sau priorități + Pure Pursuit | Pure Pursuit + cedare determinată geometric din observația ego | Etichete contradictorii la priorități pe ID; −6 h până la 5 dec |
| ③ | Curriculum | $C(e) = w_1 N + w_2 d_{\min}^{-1} + w_3 \sigma$; epoci | $C(e) \in [0,1]$ cu proximitate mărginită; comparație la număr egal de actualizări | $d_{\min}^{-1}$ nedefinit/divergent; epoci inegale confundă ordinea cu bugetul |
| ④ | Referință E4 | Diferențiere + interpolare LiDAR | Extrinsecă LiDAR–șasiu + loss pe interval de scanare | Componenta $\omega_z x_{\text{offset}}$ ar fi învățată ca derapaj |
| ⑤ | Mixed-Reality | Puntea publică doar vecinii | Constructor unic de observații (min fizic/virtual pe rază, poziție scan matching în toate brațele E5) | Observații diferite sim vs. robot |
| ⑥ | E4 raportare | RMSE agregat | Separat paliere / tranzitorii; Ridge fallback | Ambiguitate de viteză la palier constant |
| ⑦ | E3 | S←1a | S←1a și S←1b | Control incomplet al transferului la student |
| §1 | Expert la $\ge 3$ agenți | Prioritate la distanță minimă / dreapta | Reper geometric asimetric în LiDAR → rang orar $1\dots 4$; cele 3 sloturi V2V selectează vecinii relevanți pentru conflict | Blocaje ciclice la 3–4 intrări simultane și vecini ieșiți din intersecție |
| §2 | Aliniere Expert–**AEGIS** | Doar frânare cinematică în sim | Arbitru nominal sincron; expertul oprește la aceeași linie ca **AEGIS** în E5 și înregistrează comanda aplicată | Politica BC ar fi învățat să intre peste linia de veto din E5 |
| §3 | Buget calendar | DAgger opțional | Dacă sesiunea ian–feb comprimă rezerva, se taie întâi DAgger | Protejează milestone-urile cu cost de replanificare 0 h |
| §4 | PlusCal (**AEGIS**) | Stare combinată pe zonă | Poziția fizică `pos[a]` separată de tabela arbitrului `phase[z], holder[z], gen[z], expired[z]` | Eliberarea greșită din tabelă nu trebuie să șteargă dovada ocupării fizice în `TLC` |
