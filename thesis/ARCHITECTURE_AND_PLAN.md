# TalOS — `ARCHITECTURE_AND_PLAN.md` (contract tehnic + metodologie PM + alocare modele)

**Versiune:** `AP-1.2` (`CCR-01`..`CCR-04` aplicate) · 30 nov 2026 · Autor: Arhitect Licență (`Opus 5.5 High`) + `CCR-01`/`CCR-04` (`gpt-6.2-astra` / PM, aprobate de Adrian) · Status: **CONTRACT ÎNGHEȚAT (`C1` închis; `C2` activ)** (modificări doar prin CCR, §B.5)
**Surse normative (în ordinea priorității):** `DECIZII.md` (21 nov) › `PROPUNERE_ARHITECTURA.md` `v0.3.3` › `RED_TEAM_SCENARIO_REWARD.md` › `RED_TEAM_FOLLOWUP.md` › `RED_TEAM_CRITIQUE.md` › `iclp/PLAN_AEGIS.md` (GO formal) › `sa_labs/HARDWARE_AND_ROS2_CONTEXT.md` (Labs 1–6) › `ALTERNATIVE_ARHITECTURA.md`.
**Constrângeri blocate (nu se redeschid aici):** `ML-1` · `1a`+`1b` cu `S←1a` și `S←1b` · `2a` pe `C(e) ∈ [0,1]` la număr egal de actualizări · `3a` BC din Pure Pursuit + reper asimetric vizibil în LiDAR (rang orar `1..4`) + arbitru nominal sincron aliniat la linia de oprire AEGIS · `4a` · GT LiDAR cu extrinsecă + loss pe interval · `obs_builder` unic · DAgger tăiat primul.

**Scenariu civil operațional (`CCR-01`, 21 nov 2026):** **TalOS** verifică accesul la posturi fixe într-un exercițiu industrial de răspuns la incident. Un bon identifică postul cerut de dispecerat. O vizită reușește când agentul desemnat traversează fără coliziune linia terminală a postului înainte de timeout. Intersecția este o resursă comună tuturor misiunilor.

Notație: `[SA §x]` = valoare din `HARDWARE_AND_ROS2_CONTEXT.md`; `[NEOBS]` = `[NEOBSERVAT IN LABS 1-6]` → parametru configurabil cu placeholder, de măsurat în Labs 7+; `[DERIVAT]` = calculat din surse, nu măsurat.

---

## A. Arhitectura software & contractele de interfață

### A.0 Topologie de cod și reguli de dependență

```text
TalOS/
├── thesis/                         # Python 3.12 (uv), PyTorch — offline (sim, date, antrenare, experimente)
│   ├── configs/                    # robot.yaml, intersection.yaml, lidar.yaml, sim.yaml, dataset_*.yaml, e*.yaml
│   ├── sim2d/                      # params, vehicle, world, arbiter, priority, expert, scenario, sim, collision
│   ├── talos_py/                   # binding pybind11 → ../../workspace/src/talos_core (zero cod geometric propriu)
│   ├── ml/                         # dataset/, curriculum/, models/, train_bc.py, distill.py, train_residual.py, eval/, export/
│   ├── experiments/                # e1_curriculum/ … e5_system/ (prereg.md + run.py + plot.py)
│   ├── tools/                      # dod.py + dod_registry.yaml (verificare automată DoD)
│   ├── results/                    # versionat: summary.json, figuri, gate_*.md (mici)
│   ├── data/ runs/                 # NEVERSIONAT (.gitignore)
│   └── reports/                    # livrabile (milestone 5 dec etc.)
└── workspace/src/                  # ROS 2 Humble, C++20 (rclcpp) — online
    ├── talos_core/                 # C++20 PUR (zero ROS): geometrie, raycast, compunere scan, obs56  ← SURSA UNICĂ obs
    ├── talos_msgs/                 # msg/srv proprii
    ├── obs_builder/  policy_node/  odom_estimator/  safety_shield/  sim_bridge/
    ├── talos_stm32_bridge/         # Sem. 2: proprietar unic al /dev/ttyACM0 (DAC TX + IMU RX)
    └── talos_bringup/              # launch + parametri (sim, replay, mr)
```

| Regulă | Conținut |
|---|---|
| R-DEP-1 | `talos_core` și nucleul AEGIS (`iclp/cpp_shield/`) sunt **C++20 + std**, fără `rclcpp`. Nodurile ROS 2 sunt adaptoare subțiri peste ele. |
| R-DEP-2 | **`obs_builder` unic (decizia ⑤):** toată geometria observației (raycast pe contururi, compunere `min(fizic, virtual)`, decimare 360→36, transformări, selecția celor 3 vecini, asamblarea `o_t`) există **o singură dată**, în `talos_core`. `thesis/sim2d` o apelează prin `talos_py` (pybind11); `workspace/src/obs_builder` o apelează nativ. Fallback `F-OBS` doar dacă poarta `G-OBS` (25 nov) eșuează — vezi `BACKLOG_AND_STATUS.md`. |
| R-DEP-3 | AEGIS se consumă **1:1, fără copiere**: `safety_shield` compilează sursele din `AEGIS_CORE_DIR` (implicit `/aegis_core` în container = mount `ro` al `iclp/cpp_shield/`; nativ: `../../../iclp/cpp_shield`). Dacă directorul nu conține `aegis/reservation_manager.hpp`, se compilează în mod `PASSTHROUGH` (flag publicat pe `/talos/shield/status`). Singurul fișier care se adaptează dacă ICLP schimbă layout-ul: `safety_shield/cmake/FindAegisCore.cmake`. |
| R-DEP-4 | Containerul (`docker/docker-compose.yml`) primește 2 mount-uri `ro`: `../iclp/cpp_shield:/aegis_core:ro`, `../thesis:/thesis:ro` (tichet `S1-15a`). Nimic din `iclp/` nu se editează din TalOS. |
| R-DEP-5 | Python: `thesis/.python-version = 3.12`, mediu `uv` (Python 3.14 de sistem nu are `torch`). Antrenarea E1 rulează pe **CPU, determinist** (`torch.use_deterministic_algorithms(True)`, fire fixate); MPS doar pentru Teacher în Sem. 2. |

### A.1 Repere, convenții și parametri fizici (contract `FRAMES-1`)

**Convenții:** REP-103 (x înainte, y stânga, z sus, unghiuri CCW pozitive; `δ > 0` = viraj stânga; inversarea servo `invert_servo: true` rămâne exclusiv în lanțul `sa_car_control`). Timp logic: **`Tick` întreg = 20 ms** (50 Hz), identic cu ceasul injectat al AEGIS.

**Rezolvarea `chassis` vs. `base_link` (explicită, obligatorie peste tot):**

| Reper | Origine | Rol în TalOS |
|---|---|---|
| `base_link` | **centrul punții spate** (convenția `sa_car_control`, `delta_from_circle_diameter`) [SA §2] | Starea integratorului `(x, y, θ)`; punctul la care se definesc `v̂x, v̂y` (cinematic nominal `v_y ≡ 0` aici ⇒ orice `v̂y ≠ 0` = derapaj); originea reperului ego al observației; țintă Pure Pursuit. |
| `chassis` | centrul geometric dintre punți (SDF Gazebo, `ekf.yaml`) [SA §2] | Centrul amprentei (footprint) pentru coliziuni, distanțe, vecini. `T_base→chassis = (+L/2, 0, 0)`. |
| `laser` | `[NEOBS]` | Extrinsecă `T_base→laser = (x_l, y_l, ψ_l)` în `lidar.yaml`; placeholder `(0.090, 0.0, 0.0)` (= centrul `chassis`) până la măsurare. Simulatorul folosește **aceeași** extrinsecă ca robotul. |
| `imu_link` | SDF: `chassis + (0,0,0.02)`; fizic `[NEOBS]` | Doar pentru `odom_estimator` (Sem. 2). |

TF ROS 2: `map → odom → base_link → {chassis (static +L/2), laser (static, lidar.yaml), imu_link (static)}`. Pentru testele Gazebo (baza SDF = `chassis`) se publică static `base_link → chassis` cu `+0.0895`.

**`configs/robot.yaml` (valori normative):**

| Cheie | Valoare | Sursă |
|---|---|---|
| `wheelbase_L` | `0.180` m (dinamică) · `wheelbase_L_sdf = 0.179` (doar paritate Gazebo) | [SA §2] |
| `x_chassis_from_base` | `L/2 = 0.090` m (SDF: `0.0895`) | [DERIVAT] |
| `footprint` (centrat pe `chassis`) | `0.259 × 0.223` m (lungime × lățime, cu roți) | [DERIVAT din SDF]; dimensiunea fizică `[NEOBS]` |
| `delta_max_cmd` | `0.4614` rad (limita **comenzii**) | [SA §2] |
| `v_max_fwd` / `v_eps` | `0.50` m/s / `0.02` m/s (sub prag ⇒ `v_cmd = 0`) | [SA §2] |
| `v_rev` | neutilizat (politica e strict înainte: `v_cmd ∈ [0, 0.50]`) | decizie AP-1.0 |
| `tau_v` | `0.30` s (lag ordinul 1 pe viteză) | `ekf_custom.yaml` [SA §2] |
| `steer_rate_max` | `∞` (dezactivat, ca `max_steer_rate: 0.0`) | [SA §2] |
| `steer_gain` | `1.0` implicit; **de calibrat în Labs 7+** (vezi R-STEER) | decizie AP-1.0 |
| `dt` | `0.02` s | buclă 50 Hz [SA §4.4] |

> [!WARNING]
> **R-STEER (constatare nouă):** `sa_labs` raportează un diametru de viraj măsurat de **2.0–2.3 m** la `u_steer = ±0.53` (≡ `δ_cmd = ±0.4614`), în timp ce cinematica dă `R_base = L / tan δ_max = 0.362 m` (diametru exterior caroserie ≈ 1.05 m). Bracajul efectiv real e deci ≈ 0.16–0.18 rad. Consecințe fixate: (1) toate traseele din `sim2d` au **`R_traseu ≥ 1.15 m`**, fezabile pe robot indiferent de câștig; (2) `steer_gain` se calibrează în Labs 7+ (3 cercuri × 3 comenzi) și, dacă diferă de 1.0 cu > 10 %, datasetul se regenerează înainte de E3 (generare automată, cost ≈ 0 h-om).

### A.2 `thesis/sim2d/` — vehicul, lume, arbitru, expert, buclă

#### A.2.1 Vehicul (`vehicle.py`, contract `VEH-1`)

- Stare per agent: `(x, y, θ)` la `base_link`, `v_act` (viteza reală după lag), `u_prev = (v, δ)` aplicat la tick-ul anterior.
- **Comandă aplicată** (eticheta BC și câmpul `u_{t−1}`): `u_app = (v_c, δ_c)`, `v_c = clip(v, 0, v_max)`, `v_c = 0 dacă v_c < v_eps`, `δ_c = clip(δ, ±δ_max_cmd)`.
- Actuare: `v_act ← v_act + (k_v·v_c − v_act)·(1 − e^{−dt/τ_v})`; `δ_eff = steer_gain·δ_c + b_δ`. Perturbare persistentă per (episod, agent): `k_v = 1 + σ·ξ_v`, `b_δ = 0.1·σ·ξ_δ` rad, `ξ ~ N(0,1)` tăiat la ±2, `σ = σ_drift(e) ∈ [0, σ_max]`, `σ_max = 0.15`.
- Integrare: **arc exact** pe `dt` cu `ω = v_act·tan(δ_eff)/L` (linie dreaptă dacă `|ω| < 1e−9`). Fără derapaj în Sprint 1 (`slip_gain = 0`, cârlig pentru Sem. 2).
- Stare „măsurată” pentru observație: `v̂x = v_act + N(0, 0.02)`, `v̂y = 0 + N(0, 0.01)`, `ω̂z = ω + N(0, 0.01)` (zgomot în `sim.yaml`).

#### A.2.2 Lume și reper asimetric (`world.py`, `configs/intersection.yaml`, contract `WORLD-1`)

| Element | Specificație implicită (configurabilă) |
|---|---|
| Topologie | Intersecție în cruce, 4 brațe (N/E/S/W), trafic pe dreapta, o bandă pe sens, lățime bandă `w = 0.50` m (brațe de 1.0 m între pereți), lungime braț `A = 3.0` m. |
| Piață (zona de conflict) | Pătrat de latură `2b = 2.80` m ⇒ viraj dreapta `R = b − w/2 = 1.15` m, viraj stânga `R = b + w/2 = 1.65` m (arcuri centrate în colțurile pieței). Pereții pieței = segmente între marginea brațului și colț. |
| Zone AEGIS | **Sprint 1: `K = 1`**, `Z1` = piața întreagă (sub-caz al modelului verificat K=2; regula „trece exclusiv câștigătorul”). Extensie `K ∈ {2, 4}` cu ordine canonică doar ca ablație E5. |
| Trasee | `S`/`L`/`R` per intrare: polilinie braț → arc/dreaptă → braț ieșire; ținta = capătul brațului de ieșire. |
| **Reper asimetric** | Stâlp pătrat `0.10 × 0.10` m în piață la `(±0.75, ±0.75)` m în **cadranul** `q ∈ {NE, SE, SW, NW}`, ales **aleator per episod** (politica trebuie să citească reperul, nu să memoreze orientarea). Poziția e vizibilă din toate cele 4 linii de oprire cu piața goală și în afara oricărei amprente baleiate (≥ 2 raze din fiecare linie de oprire cu piața goală, peste pragul ≥ 1 rază din §A.2.3; marjă ≥ 0.048 m față de stâlp — exact 0.04855 m pe virajul dreapta R=1.15 m — și ≥ 0.05 m față de pereți, cf. CCR-02) — verificat prin test, nu presupus. Semnătura (unghi, distanță) diferă pe fiecare intrare (ex. q = NE: din S dreapta-departe, din E dreapta-aproape, din N stânga-aproape, din W stânga-departe). |
| **Rang orar** | Intrările se numerotează în sens orar pornind de la reper: prima intrare întâlnită în sens orar din cadranul `q` are rang 1. Ex. `q = NE` ⇒ `E=1, S=2, W=3, N=4`. Rangul **nu** apare în `o_t`; e dedus de politică din LiDAR. |
| **Linia de oprire** (comună expert ↔ AEGIS E5) | La distanța `d_line` **în amonte** de marginea pieței: `d_line = (1+σ_max)·v_max·(t_d + τ_v) + e_pos`, cu `t_d = 0.04` s, `e_pos = 0.05` m ⇒ **`0.2455` m**. Parametru de simulator în decembrie; recalibrat pe robot în Sem. 2 (dacă se schimbă cu > 0.05 m ⇒ regenerare date). |
| Regiunea de apropiere | `d_app = 1.20` m în amonte de linia de oprire. |
| Evenimente fizice | **Trecerea liniei** = bara față a amprentei depășește linia. **Ieșirea** = amprenta nu mai intersectează poligonul `Z1` după ce l-a intersectat (= „spatele șasiului a ieșit”). |

#### A.2.3 Arbitru nominal sincron (`arbiter.py` + `priority.py`, contract `ARB-1`)

`NominalArbiter` este **oglinda Python a contractului `aegis::ReservationManager`** (`PLAN_AEGIS.md`): aceleași operații și semantici — `request(agent, zone)`, `try_grant(agent, ttl) → Lease?`, `advance_to(tick)`, `try_cross(lease) → bool`, `observe_exit(lease) → ExitAck?`, `deliver(ack) → bool`, `snapshot()`; faze `FREE/RESERVED/OCCUPIED`, generație monotonă pe zonă, `Lease = (agent, zone, gen)`, tabelă separată de pozițiile fizice. Diferențe **doar de configurare** față de E5: livrare sincronă (fără pierderi/întârzieri), `ttl = ∞` (fără expirări în demonstrații — rezervate probelor shield-ului, conform Follow-up §2).

`GeometricPriority` (politică de selecție **în afara** nucleului, ca în AEGIS unde `try_grant` primește agentul ales): **dintre capetele de coloană aflate în regiunea de apropiere, cu cerere pendinte, câștigă cel cu rang minim**; pe aceeași bandă doar primul în sensul de mers poate cere. Fără ID-uri în decizie; ID-urile servesc doar la ordinea deterministă de iterare.

**Ordinea fixă într-un tick (determinism):** `advance_to(t)` → ieșiri: `observe_exit` + `deliver` (sincron) → cereri noi (capete intrate în apropiere) → dacă `Z1 = FREE`: `try_grant(câștigător)` → `try_cross` pentru titularul ajuns la linie (`dist ≤ v·dt + 1e−3`) → comenzi expert → actuare + integrare → coliziuni.

**Condiția de admitere a scenei (Follow-up §1):** la fiecare decizie de grant, fiecare candidat (a) are ≥ 1 rază din cele 360 care lovește reperul și (b) are toate celelalte capete de coloană în cele 3 sloturi V2V. Altfel episodul se **respinge și se reeșantionează**; rata de respingere per `N` se loghează în `manifest.json` și se raportează ca limită E1/E2 (inclusiv la N = 10).

#### A.2.4 Expert Pure Pursuit (`expert.py`, contract `EXP-1`)

- **Lateral:** Pure Pursuit din `base_link`: `L_d = clip(0.40 + 0.5·v, 0.35, 0.80)` m, `δ = atan(2L·sin α / L_d)`, tăiat la `δ_max_cmd`.
- **Longitudinal:** `v_ref = min(v_cruise = 0.40, v_turn = 0.30 pe arce, v_follow, v_stop)`:
  - `v_follow`: menține distanța bară-față → bară-spate a liderului de pe aceeași bandă `≥ 0.25` m (profil `√(2·a_c·s)`, `a_c = 0.8 m/s²`, cu compensarea lag-ului `s − v·τ_v`);
  - `v_stop`: dacă agentul **nu** deține un lease valid pentru `Z1`, profil de frânare care oprește bara față **înaintea** liniei de oprire (nu la marginea pieței); după `try_cross` reușit, păstrează zona până la ieșirea completă a amprentei.
- **Eticheta BC = `u_app`** (comanda efectiv aplicată, post-clamp, post-`v_eps`). Expertul rulează prin același integrator ca politica.
- **Criterii de acceptanță (poarta `G-EXP`):** fără lease, bara față nu trece niciodată linia și se oprește în `[0, 0.10]` m înaintea ei (500 apropieri aleatoare); traseu solo: eroare laterală p95 ≤ 0.05 m; flotă `N ∈ {2, 3, 5}`: succes ≥ 98 %, coliziuni 0, timeout ≤ 2 % (200 semințe/N); `N = 10`: raportat (nu prag).

#### A.2.5 Buclă de simulare și scenarii (`sim.py`, `scenario.py`, `collision.py`, contract `SIM-1`)

- 50 Hz; **LiDAR la 10 Hz cu ZOH** (la fiecare al 5-lea tick), 360 raze × 1° din originea `laser`, `r_min = 0.05`, `r_max = 6.0` m `[NEOBS → lidar.yaml]`, zgomot `σ_r = 0.01` m; ego exclus din propriul raycast.
- **Timing observație (identic cu robotul):** blocul geometric (LiDAR, țintă, vecini) se calculează **la timpul scanării** și se ține până la scanarea următoare; blocul propriu (`v̂x, v̂y, ω̂z, u_{t−1}`) se actualizează la fiecare tick.
- Coliziune = suprapunere SAT între amprente sau amprentă–perete. Agentul lovit e înghețat (rămâne obstacol) și marcat eșuat.
- Terminare per agent: **succes** = `base_link` trece linia de capăt a brațului de ieșire fără coliziune până la `T_max(N) = 30 + 9·N` s; **deadlock** = toți agenții rămași cu `v < v_eps` timp de 10 s.
- Scenariu (determinat integral de `episode_seed`): `N`, intrare + traseu per agent (`S:L:R = 0.5:0.25:0.25`), coloane cu pas ≥ 0.51 m, întârzieri de start `U[0, 3]` s, `σ_drift ~ U[0, σ_max]`, cadran reper `q`.
- **Spații de semințe disjuncte:** `train 1_000_000+i`, `val 2_000_000+i`, `test 3_000_000+i`, `heldout_n10 4_000_000+i`, `rollout_eval 9_000_000+i`.
- Replay determinist: aceeași sămânță ⇒ hash SHA-256 identic al traiectoriilor.

### A.3 Constructorul unic de observații (`talos_core`, contract `OBS-1`, `obs_version = "obs56-v1"`)

| Index | Câmp | Unitate / definiție |
|---|---|---|
| 0–2 | `v̂x, v̂y, ω̂z` | la `base_link`, în reperul `base_link` (sim: adevăr + zgomot; robot: `odom_estimator`) |
| 3–4 | `u_{v,t−1}, u_{δ,t−1}` | comanda **aplicată** la tick-ul anterior (post-shield pe robot) |
| 5–7 | `Δx, Δy, Δθ` țintă | în reperul `base_link` la timpul scanării; `Δθ ∈ (−π, π]` |
| 8–43 | 36 sectoare LiDAR | sectorul `k` acoperă `[10k − 5°, 10k + 5°)` în reperul `laser` (după `ψ_l`), `k = 0` înainte, CCW; valoare = **min** pe razele sectorului, în m, tăiată la `r_max` |
| 44–55 | 3 sloturi × `(Δx, Δy, Δvx, Δvy)` | poziția `chassis` a vecinului față de ego `base_link`, în reperul ego; `Δv = Rᵀ(v_j − v_ego)`; zero-padding |

**Preprocesare model (`CCR-04`, 30 nov):** `talos_core::build_obs56`, shard-urile și `/talos/obs` furnizează întotdeauna vectorul brut `obs56-v1`; masca opțională de intrare (în `CCR-04`: fixarea exclusivă a `z[..., 3] = 0` pentru `u_{v,t−1}` după normalizarea `z`-score, păstrând `z[..., 0] = v̂x` activ pentru cuplajul `ML-1` cu `ResidualOdomNet`) aparține exclusiv preprocesării `PolicyNet` / checkpoint-ului / wrapperului ONNX.

**Funcții `talos_core` (API stabil, aceleași în sim și pe robot):**

| Funcție | Contract |
|---|---|
| `resample_to_360(LaserScan-like)` | Robot: binare min pe 360 × 1° din orice `angle_increment`; razele invalide → `r_max`. |
| `raycast(origin_pose, segments, obbs) → float[360]` | Raze vs. segmente statice și amprente orientate. |
| `compose_scan(phys[360], virt[360]) → float[360]` | **min element cu element, înainte de decimare** (decizia ⑤). Sim: `phys` = raycast pe harta statică, `virt` = raycast pe toate amprentele; MR: `phys` = LiDAR real, `virt` = agenții virtuali. |
| `decimate36(scan360) → float[36]` | Min pe sectoare. |
| `select_neighbors(ego, others, map) → ≤3` | Candidat relevant = în raza `R_nb = 6.0` m (`CCR-03`, egală cu `r_max` și acoperind liniile/regiunile de apropiere opuse la `3.585–5.97 m`), **nu** a ieșit din intersecție (cu excepția liderului imediat al ego pe aceeași bandă de ieșire) **și**, dacă se află în amonte de `Z1` pe o bandă de intrare, este fie **capul fizic de coloană** al acelui braț, fie **liderul imediat al ego** pe aceeași bandă de intrare (`CCR-03`). Sortare după distanța `chassis–chassis`, egalități după ID. Toate condițiile se calculează exclusiv din geometria hărții, nu din starea internă a simulatorului. |
| `build_obs56(...) → float[56]` | Asamblare conform tabelului; returnează și `obs_version`. |

**Test de acceptanță (Red Team ⑤):** replay-ul unei scene cu 4 vecini (unul ascuns după un perete) produce identic distanța la perete și aceleași 3 sloturi la 10 replay-uri și identic între `ctest` (C++) și `pytest` (Python, prin `talos_py`).

### A.4 Schema datasetului și scorul `C(e)` (`ml/dataset/`, contract `DATA-1`)

**Scor de dificultate (calculat în generator pe traseele nominale, fără cedare și fără linie de oprire):**
- `S_prox = max(0, 1 − d_min^nom / d_ref)`, `d_ref = 0.259` m (lungimea amprentei), `d_min^nom` = distanța minimă între contururi (0 la suprapunere) pe toate perechile și tick-urile; `S_prox = 0` pentru solo.
- `S_N = (N − 1)/(N_max − 1)`, `N_max = 10` (fix, inclusiv pentru episoadele ținute deoparte).
- `S_σ = σ_drift / σ_max`, `σ_max = 0.15`.
- **`C(e) = (S_prox + S_N + S_σ)/3 ∈ [0, 1]`** (ponderi egale; vectorul de ponderi = ablație ulterioară).

**Split-uri (episoade separate înainte de eșantionarea cadrelor):** `train / val / test` pe `N ∈ {1, 2, 3, 4, 5}`; `heldout_n10` = toate episoadele cu `N = 10`, excluse din antrenare **și** din selecția modelului (E2). Țintă D0: ≥ 300 k cadre train.

**Eșantionarea cadrelor:** pas 5 tick-uri (10 Hz) cu fază aleatoare per (episod, agent) ⇒ vechimea blocului geometric (0–80 ms) e reprezentată uniform, ca la rulare. În datasetul derivat `D1` (`CCR-04`, construit din aceleași episoade, agenți, split-uri și faze ca `D0`), se păstrează doar rândurile cu `tick · dt ≥ start_delay[agent]` (inclusiv toate opririle legitime ulterioare în trafic) și se recalculează `n_frames`, `manifest.json` și `norm.json` pe `D1/train` (`307 128` cadre păstrate, `19 941` eliminate).

| Fișier | Conținut |
|---|---|
| `data/<id>/manifest.json` | `dataset_id`, `config_sha256`, `git_sha`, `obs_version`, `talos_core_version`, `generator_version`, contoare per split, rate de respingere per `N`, tabel expert (succes/coliziuni/timeout) |
| `data/<id>/episodes.jsonl` | per episod: `ep_id, seed, split, N, sigma_drift, landmark_q, routes[], d_min_nom, S_prox, S_N, S_sigma, C, expert_outcome{success[], collisions, timeouts, deadlock}, n_frames` |
| `data/<id>/<split>/shard_XXX.npz` | `obs56 f32[F,56]`, `act f32[F,2]` (`u_app` în unități fizice), `scan360 u16[F,360]` (mm, privilegiat pentru Teacher 1a), `nbrs_all f32[F,9,6]` (`Δx, Δy, Δvx, Δvy, rang, relevant`; privilegiat), `ep_id i32[F]`, `agent_id u8[F]`, `tick i32[F]`, `C f32[F]` |
| `data/<id>/norm.json` | medie/abatere pe `train` pentru `obs56`; normalizare acțiuni fixă: `v/v_max ∈ [0,1]`, `δ/δ_max ∈ [−1,1]` |

### A.5 `thesis/ml/` — pipeline PyTorch E1–E4

#### A.5.1 Protocolul de comparație curriculum (contract `CUR-1`, RQ1)

1. Episoadele `train` se sortează după `C` (egalități după `ep_id`) și se taie în **treimi cu număr egal de cadre** (diferență ≤ 1 episod).
2. În fiecare treime: amestecare cu `batch_seed`, minibatch-uri de `B = 256`, restul aruncat (contorizat, identic pentru toate regimurile) ⇒ listă fixă `L = L_ușor ⊕ L_mediu ⊕ L_greu`. Pentru comparații factoriale între dataseturi cu număr diferit de cadre eligibile (`CCR-04`: `D0` vs. `D1`), după amestecarea în fiecare treime cu `batch_seed` se aplică plafonul comun `max_third_batches = (398, 401, 400)` (`|L| = 1 199`, `U = 3 597`), păstrând compoziția pe treimi, frontiera Fazei 1 și cele `E_c = 2` treceri comune complete.
3. Faza 1 (o trecere prin `L`): **Curriculum** = `L_ușor → L_mediu → L_greu`; **Anti** = `L_greu → L_mediu → L_ușor` (aceeași ordine internă în fiecare treime); **Uniform** = permutare globală `π_u(L)`.
4. Faza 2 comună: aceeași permutare `π_c(L)`, repetată `E_c = 2` ori, **identică** pentru cele trei regimuri.
5. Pe triplet `s`: același `init_seed = s`, `batch_seed = s`, `π_u`, `π_c` ⇒ **mulțimea de minibatch-uri și numărul total de actualizări `U = (1 + E_c)·|L|` identice** (verificat prin hash-uri în log).
6. Checkpoint-uri la `U/10, 2U/10, …, U`; fiecare evaluat în rollout închis pe semințele `rollout_eval`.
7. **Graficul 5 dec:** succes rollout (fracția de episoade în care toți agenții reușesc, fără coliziune) vs. actualizări, medie ± min/max pe semințe, pentru cele 3 regimuri + linia expertului + marcaj la sfârșitul fazei 1.

#### A.5.2 Modele (contract `MODEL-1`)

| Model | Intrare → ieșire | Arhitectură | Când |
|---|---|---|---|
| `PolicyNet` / Student | `o_t ∈ ℝ⁵⁶` (z-score) → `(v̂/v_max, δ̂/δ_max)` | MLP 56→128→64→2, ReLU; ieșiri `sigmoid` / `tanh`; **15 682 parametri** (test exact) | Sprint 1 (BC), E3 (distilat) |
| `Teacher-1a` | `scan360` + ego(5) + țintă(3) + toți vecinii `nbrs_all` (set ≤ 9) | encoder 1D-CNN pe scan + Transformer pe token-uri vecini (4 straturi, `d = 128`), ~0.5–1 M param. | E3 |
| `Teacher-1b` | aceleași **56** intrări | aceeași familie (token-uri: ego+țintă, 36 sectoare, 3 sloturi), capacitate comparabilă (±20 % parametri) | E3 |
| `S←1a`, `S←1b` | 56 | Student; `L = α·MSE(u_S, u_T) + (1−α)·MSE(u_S, u_exp)`, același `α = 0.5`, normalizare, inițializare, batch-uri și `U` | E3 |
| `ResidualOdomNet` | fereastră cauzală `H = 10` × `[u_v, u_δ, a_x, a_y, ω_z]` = 50 | MLP 50→64→32→2 (~5 k) → `Δv̂ = (Δv̂x, Δv̂y)` | E4 |
| `Ridge` | aceeași fereastră | liniar, închis analitic (vezi A.5.3) | E4 (fallback E5) |
| Nominal | `u` | `v_nom` = lag `τ_v` pe `v_cmd` (același model ca `VEH-1`), `v_y,nom = 0` | E4 bază |

BC: MSE pe acțiuni normalizate, AdamW (`lr = 1e−3`, `wd = 1e−4`), fără early stopping (buget fix `U`). Export: `torch.onnx.export` opset 17 + test de paritate `onnxruntime` ≤ 1e−5.

#### A.5.3 `ResidualOdomNet` — referința LiDAR și loss-ul pe interval (contract `ODOM-1`, RQ3)

- **Extrinsecă configurabilă** `T_base→laser = (x_l, y_l, ψ_l)` din `lidar.yaml` (`[NEOBS]`, măsurată în Labs 7+). Dacă odometria publicată (`rf2o` / `slam_toolbox`) descrie senzorul, pozele se transformă **o singură dată** la `base_link`: `P_base = P_laser ∘ T_base→laser⁻¹`, **înainte** de orice diferențiere (elimină componenta falsă `ω_z·x_l`).
- **Loss pe interval, fără interpolare:** pentru scanări consecutive `k, k+1`: `Δp_ref = R(θ_k)ᵀ (p_{k+1} − p_k)`; `Δp_pred = Σ_{t∈(t_k, t_{k+1}]} R(θ_t − θ_k)·v̂_t·Δt`, cu `θ_t` din orientarea BNO055; `ℓ_k = ‖Δp_pred − Δp_ref‖² / (t_{k+1} − t_k)²` (eroare de viteză medie). **Același operator** pentru nominal, Ridge, MLP. Ridge: `Δp_pred` e liniar în parametri ⇒ cele mai mici pătrate regularizate pe matricea de design acumulată pe interval.
- Date: trasee întregi separate înainte de ferestruire; calibrare imbricată `K = 5 ⊂ 10 ⊂ 20`; repaus, drepte, viraje în ambele sensuri lângă colțuri vizibile; baterie/suprafață ținute deoparte.
- Raportare: eroare separat **paliere vs. tranzitorii**, drift la 10 s, fracția de intervale respinse (scanare lipsă / scor de aliniere sub prag). Afirmație susținută: **acord cu odometria LiDAR**. Dacă MLP ≤ Ridge pe traseele rezervate ⇒ brațul rezidual din E5 folosește Ridge.
- IMU → 50 Hz: media cauzală a eșantioanelor de 100 Hz din tick-ul de 20 ms.

### A.6 `workspace/src/` — noduri ROS 2 (contract `ROS-1`)

| Topic / serviciu | Tip | Rată | QoS | Producător → consumator |
|---|---|---|---|---|
| `/scan` | `sensor_msgs/LaserScan` | `[NEOBS]` | sensor data | LiDAR fizic → `sim_bridge` |
| `/talos/scan_composed` | `sensor_msgs/LaserScan` (360 × 1°, `frame_id: laser`) | rata scanării | sensor data | `sim_bridge` → `obs_builder` (**singura** intrare LiDAR a observației) |
| `/talos/pose` | `geometry_msgs/PoseWithCovarianceStamped` (`base_link` în `map`) | ~10 Hz | reliable | scan matching (MR) / `sim_bridge` (sim) → `obs_builder`, `safety_shield`, `aegis_arbiter` |
| `/talos/v2v` | `talos_msgs/V2VStateArray` (`agent_id, stamp, x, y, θ, v` la `base_link`, `map`) | 50 Hz | reliable | `sim_bridge` → `obs_builder`, `aegis_arbiter` |
| `/talos/goal` | `geometry_msgs/PoseStamped` | la schimbare | transient local | bringup → `obs_builder` |
| `/imu/data` | `sensor_msgs/Imu` (orientare, `ω` rad/s, accelerație totală) | 100 Hz | sensor data | `talos_stm32_bridge` → `odom_estimator` |
| `/imu/linear_accel` | `geometry_msgs/Vector3Stamped` (registre LIA BNO055, fără gravitație) | 100 Hz | sensor data | idem |
| `/talos/odom_est` | `nav_msgs/Odometry` (twist = `v̂x, v̂y, ω̂z` la `base_link`) | 50 Hz | reliable | `odom_estimator` → `obs_builder` |
| `/talos/obs` | `talos_msgs/Observation` (`float32[56] data`, `string obs_version`, `stamp_scan`) | 50 Hz | reliable | `obs_builder` → `policy_node` |
| `/talos/cmd_policy` | `ackermann_msgs/AckermannDriveStamped` | 50 Hz | reliable | `policy_node` → `safety_shield` |
| `/talos/cmd_applied` | `ackermann_msgs/AckermannDriveStamped` | 50 Hz | reliable | `safety_shield` → `odom_estimator`, `obs_builder` (`u_{t−1}`), adaptor actuare |
| `/talos/shield/status` | `talos_msgs/ShieldStatus` (`mode: AEGIS/PASSTHROUGH`, `lease`, `veto`) | 50 Hz | reliable | `safety_shield` → logging E5 |
| `/aegis/request`, `/aegis/try_cross` | `talos_msgs/srv/LeaseRequest`, `TryCross` | la eveniment | — | `shield_adapter` → `aegis_arbiter` (client async; până la răspuns robotul e ținut la linie) |
| `/aegis/grants`, `/aegis/exit_confirm` | `talos_msgs/Lease`, `talos_msgs/ExitAck` (`agent, zone, gen`) | la eveniment | reliable, keep-all | `aegis_arbiter` ↔ `shield_adapter` |

| Nod | Contract |
|---|---|
| `obs_builder` (C++20) | Timer 50 Hz; la fiecare `/talos/scan_composed` nou recalculează blocul geometric cu `/talos/pose` și V2V interpolate la `stamp_scan` (ZOH până la scanarea următoare); blocul propriu din `/talos/odom_est` + `/talos/cmd_applied`. Apel exclusiv `talos_core::build_obs56`. |
| `policy_node` (C++20) | ONNX Runtime (CPU; delegat NPU i.MX95 evaluat în E3), batch 1; din `CCR-05` / `C3-04`, transformarea completă (`z`-score `D2/train` → mască `[3]` → denormalizare la unități fizice) este înglobată o singură dată în graful ONNX (`RawObsPolicy.export_onnx`, opset 17), deci `policy_node` pasează `obs56` brut și publică direct `(v_cmd, delta_cmd)` fizice (`.json`-ul de lângă `.onnx` rămâne strict pentru proveniență/audit). Sprint 1: stub `(0, 0)`. |
| `safety_shield` | `aegis_arbiter_node`: găzduiește **1:1** `aegis::ReservationManager` (R-DEP-3), `advance_to(tick)` la 50 Hz, selecție cu aceeași `GeometricPriority` (port C++ în `talos_core`, Sem. 2), `observe_exit` din poziții, `deliver` la sosirea `ExitAck` cu tripletul grantului. `shield_adapter_node` (per robot): trece `cmd_policy` neschimbat cât timp bara față e înaintea liniei sau deține `OCCUPIED`; la linie fără `try_cross` reușit ⇒ `v = 0` (δ păstrat); publică **comanda efectiv aplicată**. TTL în E5: `ttl_ticks` configurabil (ex. 150 = 3 s). |
| `odom_estimator` (C++20) | Moduri `nominal / ridge / mlp` (parametru, comutabil pentru E5); fereastra `H = 10` la 50 Hz; latență < 1 ms; publică `/talos/odom_est`. Sprint 1: modul `nominal`. |
| `sim_bridge` (rclpy) | **Sim/replay:** publică scan compus, pose, V2V dintr-un episod `sim2d`. **MR (Sem. 2):** găzduiește motorul `sim2d` pentru agenții virtuali (politică ONNX), inserează robotul real ca amprentă externă (pose din scan matching), calculează `virt = raycast` din poza `laser` a robotului real pe amprentele virtuale la `stamp_scan` și publică `compose_scan(resample_to_360(/scan), virt)`. Poziția pentru aliniere și arbitraj vine din scan matching **în toate brațele E5**. |
| `talos_stm32_bridge` (Sem. 2) | **Proprietar unic** al `/dev/ttyACM0` (`serial_bridge_node` din Lab 4 îl deschide `exclusive=True`, deci nu pot coexista două noduri). TX: cadrul de 5 octeți `<HHB` + `avoid_newline_byte`, watchdog 0.35 s, 5 cadre neutre la deschidere/închidere — păstrate identic. RX: pachet IMU v2. Intrare: `/talos/cmd_applied` → `(v, δ)` → mapare calibrată `u_from_speed` / `u_from_steer` (tabelele din `car_params.yaml`) → DAC. |

**Extensia IMU Lab 6 → 100 Hz (contract `IMU-2`, Sem. 2):** firmware `BNO_RATE = 10` ms, citește `QUA_DATA`, `GYR_DATA`, `LIA_DATA` (+ `ACC_DATA`) în `NDOF`; `AXIS_MAP_CONFIG` setat astfel încât axele să respecte REP-103 (test: accelerare înainte ⇒ `a_x > 0`, viraj stânga ⇒ `ω_z > 0`). Pachet v2 (înlocuiește cadrul de 24 B fără antet): `0xAA 0x55 | seq u16 | tick_ms u32 | quat 4×i16 | gyro 3×i16 | lia 3×i16 | acc 3×i16 | crc8` = 35 B × 100 Hz = 3.5 kB/s (≪ 11.5 kB/s la 115 200 baud). Gazda: mapare `tick_ms → timp ROS` prin filtru de offset, pierderi detectate din `seq` (poartă E4: < 1 % pierderi).

### A.7 Alocarea bonurilor în simulare, după C2 (contract `TASK-1`, `CCR-01`)

Un adaptor experimental din `thesis/experiments/task_assignment/` transformă un val de bonuri (≤ 4 bonuri distincte per val) și graful bipartit de eligibilitate $F$ într-o listă de curse `WORLD-1` cu câte o țintă per agent lansat (injectată în câmpurile 5–7 ale `obs56-v1`, fără modificarea `PolicyNet`, `talos_core`, `D0` sau a protocoalelor `E1–E5`, care își păstrează atribuirea prestabilită).

- **Registru atomic de bonuri:** cheie `(val, bon)`, stare `liber → atribuit → confirmat/eșuat`; acordă cel mult un titular per bon și un bon per agent; decizia se închide înainte de plecare; fiecare bon este creditat o singură dată (idempotent la duplicate; confirmări din valuri închise ignorate).
- **Regimuri comparate pe aceleași rulări/valuri (`m*` = cuplaj maxim):**
  1. **Global ($G = D/M - 0.1\,T/H$):** cuplaj de cardinal `m*` și timp nominal minim, departajare statică fixă (măsoară patologia de *idle* repetitiv pe agenții de rezervă).
  2. **Particular Greedy ($P_i = d_i - 0.1\,s_i/H$, control 1 rundă & 2 runde):** fiecare agent cere independent bonul cu cost nominal $c_{ij} = \min(1, t_{ij}/H)$ minim; registrul acordă atomic unui singur solicitant (măsoară conflictele de intenție $Q$ și pierderile de acoperire).
  3. **Mixt cu Rotație Lexicografică ($R_i = \frac{1}{2}G + \frac{1}{2}P_i + 0.1\,d_i\frac{a_i}{1+a_i} - 0.1\,I - 0.1\,Q$):** între cuplajele de cardinal `m*`, maximizează lexicografic vechimea eligibilă $a_i$, apoi minimizează plecările cumulate, apoi timpul nominal total.
- **Metrici & poartă (`RED_TEAM_SCENARIO_REWARD.md` Faza 3):** evaluatorul calculează toate cele 3 recompense pe fiecare rulare și raportează acoperirea $D/M$, makespan-ul valului, `% idle evitabil` $I = 100\cdot\Sigma(m^* - \text{plecări})/\Sigma m^*$, `% conflicte de intenție` $Q$, numărul maxim de valuri eligibile consecutive fără plecare și testul simetric cu 3 roboți / 2 bonuri (6 valuri `AB, AC, BC, AB, AC, BC`).

---

## B. Metodologia de Project Management (decizie finală) și protocolul operațional

### B.1 Comparație și decizie

| Criteriu | Scrum adaptat (1 dev + agenți) | **Dual-Track: Kanban timeboxed + Hypothesis Gates** | Shape Up pur / Stage-Gate pur |
|---|---|---|---|
| Termene fixe (5 dec, 15 dec, ian–feb) | Sprinturi fixe, dar scopul se negociază în ceremonii | Dată fixă, scop variabil, cu scară de tăieri pre-decisă | Shape Up: cicluri de 6 săpt. (prea lungi pentru 5 dec); Stage-Gate: bun pentru porți, slab pentru fluxul zilnic |
| Experimente ML (rezultat necunoscut) | Story points fără sens pe rezultate incerte; „Done” ambiguu | Card de pre-înregistrare + regulă de decizie + ramură de rezervă fixată **înainte** de rulare | Stage-Gate acoperă; Shape Up nu |
| Cost de ceremonie pentru 1 student | Mare (planning, review, retro, velocity) | Mic: verificare zilnică automată a DoD + revizie săptămânală de 20 min | Mediu |
| Executanți CLI cu context scurt | Necesită traducerea poveștilor în tichete | Tichetul atomic **este** promptul (contract + DoD executabil) | — |
| Capacitate variabilă (sesiune, aplicații) | Velocity instabil | Index de buffer recalculat zilnic; tăieri declanșate numeric | — |

**DECIZIE: Dual-Track Gated Kanban (DTGK)** — varianta 2, rafinată:

1. **Cicluri cu dată fixă** ancorate pe termenele dure (`C1` = Sprint 1: 21 nov – 5 dec; `C2`: 6 – 14 dec, fără funcționalități noi, doar rulări E1 + material UBC; `C3`: 15 dec – 31 ian, capacitate redusă; `C4`: 1 – 28 feb; apoi lunar). „Sprint 1” rămâne doar numele lui `C1`. Analiza de alocare `TASK-1` (§A.7) este un **card `Track H` separat în `C3/C4`**, după baseline și preregistrare, cu timebox `16 h` și cale permisă `thesis/experiments/task_assignment/` — tichetele/porțile `C1` și fereastra `C2` (`E1` + UBC) au prioritate absolută.
2. **Track D (determinist — cod, simulator, ROS 2):** Kanban cu **WIP ≤ 2** (o bandă Python / Codex, o bandă C++ / ROS 2 / Claude Code), fiecare tichet cu timebox în ore. La **150 % din timebox** tichetul se oprește automat: PM-ul îl împarte, îl taie sau schimbă executantul; nu se prelungește fără o tăiere echivalentă.
3. **Track H (ipoteze — E1–E5):** fiecare experiment are `prereg.md` înghețat înainte de rulare (ipoteză, metrică, regulă de decizie, buget de calcul, ramură de rezervă); rezultatul declanșează la poartă `GO / PIVOT (ramura de rezervă) / KILL`. Re-rularea cu configurație schimbată cere card nou (fără p-hacking).
4. **Fără story points:** doar ore; raportul real/timebox se urmărește pentru calibrare.
5. **Scară de tăieri pre-decisă** per ciclu (în `BACKLOG_AND_STATUS.md`); **DAgger e primul element tăiat** în orice compresie din Sem. 1 târziu / sesiune.

### B.2 Protocolul sesiunii PM (`Sonnet` / `Orchestrator Argon`, Antigravity Desktop)

**Citește (în această ordine, fără cod sursă):**
1. `thesis/BACKLOG_AND_STATUS.md` — secțiunile *Stare curentă*, *Jurnal* și tichetele `IN_PROGRESS` / următoarele `TODO` din calea critică.
2. Ieșirea `cd thesis && uv run python tools/dod.py --summary` (ultimele rezultate din `status/dod_log.jsonl`).
3. `git log --oneline -15` și `git diff --stat <ultimul commit revizuit>..HEAD`.
4. Din `ARCHITECTURE_AND_PLAN.md` **doar** secțiunile de contract citate de tichetele următoare.
5. Din `DECIZII.md` doar *Întrebări deschise & Pași următori*.

**Pași fixi:**
1. **Verifică DoD automat:** pentru fiecare tichet raportat gata, rulează `uv run python tools/dod.py <ID>`. Scriptul rulează comenzile din `dod_registry.yaml`, verifică artefactele cerute, verifică `git diff --name-only <base>..HEAD ⊆ allowed_paths` și adaugă un rând JSON în `status/dod_log.jsonl`. **`DONE` numai dacă `pass = true` și commit-ul există**; executanții nu își marchează singuri tichetele.
2. **Regula celor două eșecuri:** două DoD picate la rând pe același tichet ⇒ schimbă familia de executant (Codex ↔ Claude Code) și cere review `gpt-6-astra`; dacă problema e în contract ⇒ CCR (B.5).
3. **Actualizează starea:** PM-ul este singurul care scrie coloana `Status`, *Stare curentă* și *Jurnal* din backlog.
4. **Evaluează declanșatoarele de tăiere (B.3).**
5. **Emite ≤ 2 prompturi** (WIP), în formatul din B.4.
6. **Închide sesiunea** cu un rând în *Jurnal*: `data | DONE | IN_PROGRESS | BI (ore) | decizii | următorul pas`.

**Ritm:** sesiune zilnică ≤ 15 schimburi; revizie săptămânală duminică (20 min): porți, BI, tăieri și capacitatea declarată de Adrian pentru săptămâna următoare (ore).

### B.3 Declanșatoare de tăiere (numerice, fără negociere)

- **Index de buffer:** `BI = capacitatea declarată până la termen − orele rămase pe calea critică (timebox × factorul real/timebox, minim 1.0)`. Dacă `BI < 0` ⇒ se taie imediat următorul element din scara ciclului; dacă `BI < 10 %` din orele rămase ⇒ alertă în *Jurnal*.
- **DAgger (regulă permanentă):** se marchează `CUT` automat dacă **oricare** dintre: (a) `G-BC` arată că nu e necesar (`BC_succes ≥ 0.8 × expert_succes` pe `N = 5`); (b) capacitate declarată < 6 h/săpt. două săptămâni consecutive în `C3`/`C4`; (c) `BI(E1 final, 28 feb) < 8 h`; (d) poarta intermediară E1 neatinsă la 15 ian. Efect: se raportează degradarea BC în rollout; cost de replanificare 0 h. Consemnarea în `DECIZII.md` o face Orchestratorul.
- **Porți ratate:** fiecare poartă are ramura de rezervă scrisă în backlog; la ratare PM-ul aplică ramura **în aceeași sesiune**.

### B.4 Formatul promptului de execuție către CLI (Outcome-First & Contract-First)

**Principiu de execuție (decis 20–21 nov):** Modelele executante (`gpt-6.2-sol/astra`, `Claude Sonnet/Opus 5.5`, `Gemini 4 Argon/Neon/Hydrogen` cu Orchestrator) au **autonomie completă pe implementarea internă** (arhitectură internă de module/funcții, helperi, structuri de date). PM-ul le impune **exclusiv**: (1) **Outcome-ul așteptat**, (2) **Contractele de interfață `A.*`** (semnături, unități, repere, formate I/O), (3) **căile permise** și (4) **comanda automată DoD** — fără micromanagement de cod ca pentru un junior developer. Fiecare tichet emis de PM specifică obligatoriu atât **modelul primar**, cât și **2 alternative din pool-uri de cotă diferite** (`codex` vs. `agy` vs. `claude`), pentru echilibrarea creditelor.

```text
[TICHET] <ID> — <titlu>            [TIMEBOX] <h> (stop dur la 150%)
[MODEL PRIMAR] <cli>/<model>       [ALTERNATIVE COTĂ] (1) <alt-pool-1/model> | (2) <alt-pool-2/model>
[ROL] Executant autonom (Outcome-First). Decizi singur structura internă și detaliile de implementare. NU schimbi contractele publice (§A.*); ambiguitate de contract ⇒ te oprești și raportezi.
[CĂI PERMISE] <listă exactă de căi>        [INTERZIS] orice altă cale; iclp/**; sa_labs/**; DECIZII.md
[CITEȘTE ÎNTÂI] thesis/ARCHITECTURE_AND_PLAN.md §<secțiuni>; <max. 2 fișiere de cod deja existente>
[CONTRACT] <semnături publice, unități, repere, constante din §A.*>
[OUTCOME AȘTEPTAT] <rezultatul funcțional complet de livrat și proprietățile verificabile; detaliile interne sunt la alegerea ta>
[NON-SCOP] <ce NU modifici în acest tichet>
[DoD] rulează: <comanda exactă din dod_registry.yaml>; trebuie să iasă cu cod 0.
[COMMIT] un singur commit „<ID>: <rezumat>” care atinge doar căile permise.
[RAPORT] (1) fișiere schimbate; (2) ultimele 30 de linii din ieșirea DoD; (3) abateri de la contract (sau „niciuna”); (4) riscuri observate (max. 3 rânduri).
```

### B.5 Controlul schimbărilor de contract (CCR)

Orice modificare a unei secțiuni `A.*` (semnături, unități, repere, protocol E1) se deschide ca rând în *Jurnal abateri / CCR* din backlog. Review de impact: `codex` / `gpt-6.2-astra` (gratuit pentru cota Claude); aprobare: Adrian; redactare chirurgicală în acest fișier: `Opus 5.5` (sesiune scurtă) sau `gpt-6.2-astra` dacă cota Claude < 10 %. Consemnarea în `DECIZII.md`: Orchestratorul. Ajustările cerute de Prof. Ionescu urmează același flux.

#### Jurnal CCR · CCR-05 (2026-12-04)

Adrian (PM) a aprobat CCR-05 pe 2026-12-04, cu verdictul ASTRA **APPROVE WITH REVISIONS**. Spike-ul exploratoriu pe `val` din `639159c` motivează testarea intervenției. Referințele istorice sunt `189bc8e` (main), `81a50a7` (milestone C1) și `3203085` (UBC/C2).

D2 păstrează selectorul D1 și adaugă DART pe bracaj, cu σδ = 0,08 rad în ferestre de 10 tick-uri. Politica folosește masca [3] după normalizare, cu v̂x = obs56[0] activ. Pentru acest experiment se aplică [preregistrarea CCR-05](experiments/e1_curriculum/prereg_ccr05.md).

| Tichet | Livrabil |
|---|---|
| CCR05-01 | CCR, preregistrare, liste istorice înghețate și verificarea precedenței |
| CCR05-02 | Colecția D2/train și auditul admiterii, etichetelor și normalizării |
| CCR05-03 | Antrenările E1-v2 și auditul indicilor consumați în cele cinci triplete |
| CCR05-04 | Evaluările E1-v2 și E2, contrastul RQ1 și verdictul G-BC |

#### Jurnal CCR · CCR-06 (2026-12-13)

Adrian a aprobat CCR-06 pe 2026-12-13, cu verdictul ASTRA **APPROVE WITH REVISIONS**. Referințele istorice sunt `b87974e` (baza CCR-06), `3203085` (UBC/C2), `81a50a7` (milestone C1) și `189bc8e` (main la CCR-05).

[Preregistrarea CCR-06](experiments/e3_distillation/prereg_ccr06.md) fixează **E3-SIM pe D2 înghețat**, arhitecturile `MODEL-1`, distilarea online și evaluarea `SIM-1` pe loturile CCR-05. Validarea hardware `R-STEER` / `i.MX95` se tratează separat în Sem. 2.

| Tichet | Livrabil |
|---|---|
| CCR06-01 | CCR, preregistrare izolată și auditul precedenței și al intrărilor înghețate |
| CCR06-02 | Normalizare privilegiată, modele și adaptorul privat SIM-1, cu teste negative |
| CCR06-03 | Cele 20 de antrenări, auditul distilării și exportul ONNX al celor 10 modele Student |
| CCR06-04 | Cele 9.000 de episoade, paritatea BC și contrastul primar RQ2, cu auditul metricilor |

#### CCR Log · CCR-07 (2026-12-22)

Prof. dr. Radu Tudor Ionescu, the sole thesis supervisor, issued the GO-AHEAD on 2026-12-21. ASTRA issued **APPROVE WITH REVISIONS** on 2026-12-22. The English CCR-07 preregistration binds revisions R1–R10 on `c3/ccr07-topo` at audited base `14e9bba86aa8193d8276719cba6c3b3f13870248` from `main` at `dfa2803`. [CCR-07 preregistration](experiments/e2_topo/prereg_ccr07.md)

E2-topo evaluates 15 frozen E1-v2 checkpoints zero-shot on a 3-way T-junction and a 5-way star. The experiment requires an independent E0-topo expert feasibility gate, preserves the frozen 4-way reference, and uses a binding decision rule with zero re-training in this cycle. Isolate `WORLD-1`, `obs56-v1`, `talos_core`, `D0`–`D2`, the frozen `E1-v2` checkpoints, prior preregistrations, and the existing C1–C3 tests.

| Ticket | Deliverable |
|---|---|
| CCR07-01 | Isolated English preregistration and expansion of the DoD registry from 39 to 43 tickets |
| CCR07-02 | Isolated topology adapters, independent E0-topo gate, and frozen E2-topo benchmark |
| CCR07-03 | Zero-shot E2-topo evaluation with ordered replay and frozen-input provenance |
| CCR07-04 | English report, plots, 16 paired contrasts, and the audited re-training verdict |

#### CCR Log · CCR-07a (2026-12-23)

The original 5-way E0-topo cell with five agents reached 120/200 successes by 75 s and 200/200 by 93.80 s. It had zero collisions, zero deadlocks, and 109/309 admission rejections. CCR-07a freezes the revised feasibility gate before official results or policy evaluation. [CCR-07a amendment](experiments/e2_topo/amendment_ccr07a.md)

Use primary deadlines of 48 s and 75 s on the 3-way map and 60 s and 105 s on the 5-way map. Record 5-way completion at the original 48 s and 75 s deadlines for diagnosis and disclose the unequal time budgets in the CCR07-04 comparison with the frozen 4-way reference. The 5-way cell with five agents has a 40% rejection ceiling. The other cells have a 20% ceiling and all cells use the R5 held three-slot V2V rule. The CCR07-02 audit deselects the one E3 destination test named in the amendment when running the frozen C1–C3 test files.

---

## C. Matricea de alocare modele & tool-uri per tip de task (Multi-Pool cu Alternative)

**Cele 3 pool-uri disponibile în `/TalOS`:**
- **Pool `codex`:** `gpt-6.2-astra` (raționament greu/audit) · `gpt-6.2-sol` (coding rapid de precizie și boilerplate).
- **Pool `agy` (Antigravity Gemini Orchestrator):** `Gemini 4 Hydrogen` (planificare/orchestrare grea) · `Gemini 4 Argon` (lucru susținut / multi-fișier) · `Gemini 4 Neon` (rapid / rutină și boilerplate).
- **Pool `claude` (`Antigravity Claude` + `claude` CLI):** `Opus 5.5` (rar, arhitectură/review critic) · `Sonnet 5.5` (PM, C++/ROS 2).

**Reguli de protecție și echilibrare a cotei:**
1. `Opus 5.5` doar pentru: pass-uri de arhitectură, CCR-uri care ating `A.*`, pivotări de poartă (țintă ≤ 2 sesiuni/lună). Rezervă echivalentă: `gpt-6.2-astra` sau `Gemini 4 Hydrogen (Orchestrator)`.
2. PM-ul zilnic rulează de preferință pe `Gemini 4 Argon (Orchestrator)` sau `Sonnet 5.5`, citind **doar** fișierele de status/contract (fără cod sursă), astfel încât cota poate migra instant între cele 3 pool-uri (`Sonnet` ↔ `Argon` ↔ `gpt-6.2-sol`).
3. Codul se scrie **numai** prin CLI (`codex`, `claude`, `agy`). Autor ≠ revizor pentru tichetele critice pentru porți (`talos_core`, arbitru, expert, `C(e)`, lista de batch-uri).
4. Pentru **fiecare tichet emis**, PM-ul oferă explicit **[MODEL PRIMAR]** + **[ALTERNATIVE COTĂ]** din pool-uri diferite. Dacă `claude` și Antigravity împart cota Claude sau un pool coboară sub 25 %, Adrian comută pe Alternativa 1/2 din alt pool fără niciun CCR.
5. Calibrarea empirică `S1-00b` (`status/model_calibration.md`) a validat cele 5 modele active (`gpt-6.2-sol`, `Sonnet 5.5`, `Gemini 4 Neon/Argon/Hydrogen`); `Gemini 4 Neon` și `gpt-6.2-sol` preiau permanent sarcinile de boilerplate și rutină.

| Tip de task | Primar | Alternativa 1 (alt pool) | Alternativa 2 (alt pool) | Revizor | Motiv |
|---|---|---|---|---|---|
| Arhitectură, CCR, pivotare de poartă | `Opus 5.5 High` | `codex` / `gpt-6.2-astra` | `agy` / `Gemini 4 Hydrogen` (Orch.) | Adrian | Raționament global maxim |
| Orchestrare PM, status, emitere prompturi | `Antigravity` `Sonnet 5.5` | `Antigravity` `Gemini 4 Argon` | `agy cli` / `Gemini 4 Neon` | — | Bazat 100% pe fișiere |
| Python numeric (`vehicul, lume, arbitru, expert, C(e), dataset`) | `codex` / `gpt-6.2-sol` | `agy` / `Gemini 4 Argon` (Orch.) | `claude` / `Sonnet 5.5` | `gpt-6.2-astra` (porți) | Rapid și exact pe matematică/teste |
| C++20, CMake, `pybind11`, `rclcpp`, launch, `colcon` | `claude` / `Sonnet 5.5` | `codex` / `gpt-6.2-astra` | `agy` / `Gemini 4 Hydrogen` (Orch.) | `gpt-6.2-astra` | Tooling C++/ROS 2 și ABI |
| Bucle PyTorch (antrenare, rollout, distilare, rezidual) | `codex` / `gpt-6.2-sol` | `agy` / `Gemini 4 Hydrogen` (Orch.) | `claude` / `Sonnet 5.5` | `gpt-6.2-astra` (E1/E3) | Fidelitate protocol experimental |
| Boilerplate (`YAML`, `package.xml`, `msg/srv`, config, `dod_registry`) | `agy` / `Gemini 4 Neon` (Orch.) | `codex` / `gpt-6.2-sol` | `claude` / `Sonnet 5.5` | DoD automat | Economisește cotă premium |
| Orchestrare experimente, grafice matplotlib, rapoarte | `agy` / `Gemini 4 Argon` (Orch.) | `codex` / `gpt-6.2-sol` | `claude` / `Sonnet 5.5` | PM | Execuție multi-pas, izolat de Claude |
| Triere log-uri, rezumate rulări, formatare documente | `agy` / `Gemini 4 Neon` (Orch.) | `codex` / `gpt-6.2-sol` | — | — | Cel mai rapid & ieftin |
| Red team, audit experimental, review concurență | `codex` / `gpt-6.2-astra` | `agy` / `Gemini 4 Hydrogen` (Orch.) | `Opus 5.5` *(doar la blocker)* | Adrian | Cost 0 pe Claude |
| Firmware STM32 (IMU v2), validare hardware banc | `claude` / `Sonnet 5.5` + Adrian | `codex` / `gpt-6.2-astra` | `agy` / `Gemini 4 Hydrogen` (Orch.) | `gpt-6.2-astra` | C/HAL + om în buclă |
| LaTeX teză / workshop paper | `agy` / `Gemini 4 Argon` (Orch.) | `codex` / `gpt-6.2-sol` | `Opus 5.5` *(doar pass final)* | Adrian | Draft ieftin, finisaj precis |

---

## D. Decizii noi luate în acest pass (de consemnat de Orchestrator în `DECIZII.md`)

1. **Metodologie PM:** Dual-Track Gated Kanban (B.1); Sprint 1 = ciclul `C1`.
2. **`obs_builder` unic realizat ca `talos_core` C++20 pur + binding `talos_py`** (o singură implementare pentru sim și robot); `F-OBS` = fallback condiționat de poarta `G-OBS`.
3. **Repere:** `base_link` = puntea spate (starea, `v̂`, reperul ego); `chassis` = centrul amprentei (coliziuni, vecini); LiDAR prin extrinsecă configurabilă comună sim/robot.
4. **Reper asimetric** = stâlp de 0.10 m la `(±0.75, ±0.75)` în cadran aleator per episod; rang orar de la reper; `K = 1` zonă în Sprint 1.
5. **Linia de oprire** `d_line = 0.2455 m` (formulă A.2.2), parametru de simulator, recalibrat în Sem. 2.
6. **R-STEER:** trasee cu `R ≥ 1.15 m`; `steer_gain` calibrat în Labs 7+; regenerare date înainte de E3 dacă diferă cu > 10 %.
7. **`talos_stm32_bridge`** ca proprietar unic al portului serial (DAC + IMU v2 la 100 Hz).
8. **Mount-uri Docker `ro`** pentru `iclp/cpp_shield` și `thesis`; mod `PASSTHROUGH` cât timp `cpp_shield/` e gol (starea la 19 nov).
9. **Mediu Python 3.12 prin `uv`**; E1 pe CPU determinist.
