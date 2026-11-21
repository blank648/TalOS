# TalOS & AEGIS — Workspace Licență & Proiect ICLP (Adrian Diaconescu)

Structură organizată conform **Variantei W1** și alocării de modele **Q1** (confirmate 15 nov 2026): **TalOS** desemnează sistemul autonom de licență (`thesis/` + `workspace/`), iar **AEGIS** desemnează modulul formal de siguranță și proiectul opțional ICLP (`iclp/`).

## Harta spațiului

| Cale | Rol & Conținut | Cine are drept de editare |
| :--- | :--- | :--- |
| `DECIZII.md` | Jurnalul unic al deciziilor luate și milestone-urilor | Consultant Strategic (`Orchestrator` / împreună cu Adrian) |
| `PROPUNERE_ARHITECTURA.md` / `.html` | Propunerea tehnică & ML (`ML-1`, v0.3.1) pentru Prof. Ionescu | Consultant Strategic |
| `ALTERNATIVE_ARHITECTURA.md` | Alternativele evaluate și impactul lor pe experimentele `E1`–`E5` | Consultant Strategic |
| `GHID_SPIKE_MEDIU.md` | Protocol setup Docker/OrbStack ROS 2 Humble pe Mac M3 Pro | Consultant Strategic |
| `RED_TEAM_CRITIQUE.md`, `RED_TEAM_FOLLOWUP.md` | Rapoartele adversariale generate de Codex (`gpt-6-astra`) | Codex (`gpt-6-astra` — Red Team) |
| `iclp/` (**AEGIS**) | Sub-workspace izolat pentru proiectul opțional ICLP (PlusCal/TLA+, C++20, Rust/Loom, referat) | **Codex (`gpt-6-astra` Arhitect + `gpt-6.1-sol` Executant)** *(doar în `iclp/`)* |
| `thesis/` (**TalOS Core**) | Sub-workspace izolat pentru simulatorul 2D Ackermann, PyTorch (`ML-1`) și scripturi `E1`–`E5` | **Opus 5.5 — Arhitect Licență** + PM (`Sonnet`/`Argon`) + CLI *(doar în `thesis/` și `workspace/src/`)* |
| `workspace/` | Workspace `colcon` ROS 2 Humble montat în containerul din `docker/` (`safety_shield` împachetează `iclp/cpp_shield/`) | **Opus 5.5 — Arhitect Licență** + CLI |
| `sa_labs/` *(sync săptămânal ROG → GitHub → Mac)* | Laboratoarele *Sisteme Autonome* organizate curat (fără `Remus03/sa`) + `HARDWARE_AND_ROS2_CONTEXT.md` | Sync de pe ROG Strix (read-only pentru `TalOS`) |
| `docker/` | `Dockerfile` și `docker-compose.yml` pentru mediul ROS 2 Humble pe `arm64` | Consultant / Arhitect Licență |

## Fluxul de lucru între agenți (`Q1`)

1. **Consultant Strategic (această conversație):** arbitrează deciziile, menține `DECIZII.md` și filtrează recomandările între agenți.
2. **Codex Red Team (`gpt-6-astra` în `TalOS/`):** a livrat `RED_TEAM_CRITIQUE.md` și `RED_TEAM_FOLLOWUP.md` înainte de predarea către Arhitecți.
3. **AEGIS / ICLP (`iclp/`) — 100% Codex (`gpt-6-astra` Arhitect + `gpt-6.1-sol` Executant):** rulează independent din 15 nov pentru go/no-go pe 20 nov (economisind 100% din quota Antigravity Claude).
4. **TalOS / Licență (`thesis/` + `workspace/`) — `Opus 5.5 High` Arhitect $\to$ PM (`Sonnet` / `Argon`) $\to$ CLI Executors (`agy cli` / `codex` / `claude code cli`):** arhitectura și metodologia PM se stabilesc după refresh-ul de cotă de joi (19 nov), cu contextul din `sa_labs/`.
