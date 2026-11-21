# TalOS Core (`TalOS/thesis`) — Nucleul ML & Simulare Licență (ML-1 Modular)

**Regulă strictă de izolare pentru Arhitectul `Opus 5.5` (TalOS) & conversația de PM (`Sonnet` / `Argon`):**  
Această conversație planifică și editează **exclusiv** fișiere din `TalOS/thesis/` și pachetele ROS 2 din `TalOS/workspace/src/` (împachetând logica C++20 din `../iclp/cpp_shield/` (**AEGIS**) fără a duplica sau altera proiectul ICLP).

## Decizii blocate (conform `../DECIZII.md`)

- **Arhitectură aleasă:** **`ML-1` (Modulară / Decuplată)** — `PolicyNet` (56 intrări $\to$ `v_cmd, delta_cmd`), `ResidualOdomNet` (ferestre comenzi DAC + BNO055 `100 Hz` $\to \Delta v_x, \Delta v_y$) și `Safety Shield` (**AEGIS** — `ReservationManager` din `../iclp/cpp_shield/`).
- **Direcție științifică (`Opțiunea C`):**
  - *Semestrul 1:* **Data-Level Curriculum Learning (`2a`)** cu scor C(e) ∈ [0,1] și comparație la număr egal de actualizări, cu **Behavioral Cloning (`3a`)** dintr-un expert **Pure Pursuit + cedare geometrică fără cicluri** (reper asimetric în LiDAR → rang orar `1..4` + arbitru nominal sincron aliniat la linia de oprire AEGIS, v0.3.1; ORCA eliminat).
  - *Semestrul 2:* **Privileged Distillation (`1a` + control `1b`, cu S←1a și S←1b)** către modelul compact pentru NXP i.MX95 + **Few-Shot Residual Adaptation** pe robotul fizic (ground-truth primar `E4`: odometrie LiDAR cu extrinsecă și loss pe interval de scanare; secundar: cameră overhead + AprilTag).
- **Guvernanță & metodologie (`Q1`):** `Opus 5.5 High` generează într-o singură sesiune (după refresh-ul de cotă de joi, 19 nov) documentele `ARCHITECTURE_AND_PLAN.md` și `BACKLOG_AND_STATUS.md` (inclusiv alegerea metodologiei PM și recomandarea de model per task). Execuția e urmărită din conversația PM (`Sonnet` / `Argon`) și implementată task cu task prin CLI (`agy cli` / `codex` / `claude code cli`).
- **Livrabil intermediar obligatoriu:** **5 decembrie 2026** (dezvoltat integral pe MacBook Pro M3 Pro, folosind contextul hardware extras din `../sa_labs/`).

## Structura sub-folderelor

- `ARCHITECTURE_AND_PLAN.md` & `BACKLOG_AND_STATUS.md` *(de creat de `Opus 5.5 High` joi)* — Arhitectură detaliată, metodologie PM și backlog cu modele per task.
- `sim2d/` — Simulatorul cinematic 2D Ackermann ușor (5–10 agenți), reperul asimetric, arbitrul nominal sincron, zonele $Z_1 \dots Z_K$ și planificatorul expert Pure Pursuit.
- `ml/` — Generare dataset, scor de dificultate $C(e)$, `DataLoader` cu curriculum `2a`, modele PyTorch (`PolicyNet`, Teacher 1a/1b, Student, `ResidualOdomNet`) și export ONNX.
- `experiments/` — Scripturi pentru evaluările și ablațiile `E1`–`E5`, metrici și grafice reproductibile.
