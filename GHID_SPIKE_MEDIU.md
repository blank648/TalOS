# GHID SPIKE MEDIU DE DEZVOLTARE (MacBook Pro M3 Pro, fără Parallels)

_Creat: 2026-10-31 | Timebox recomandat: maximum 1.5–2 zile_

Acest document definește protocolul de testare rapidă (spike) pentru alegerea mediului local de dezvoltare și simulare pe **MacBook Pro M3 Pro (ARM64)**, **fără Parallels Desktop**, păstrând paritatea cu robotul fizic (**NXP FRDM-i.MX95**, `aarch64`, container Docker cu **ROS 2 Humble** pe Ubuntu 22.04).

---

## 1. Realitatea tehnică pe macOS ARM64 fără VM comercial (ce trebuie să știi din start)

1. **Docker pe macOS nu are passthrough GPU spre Linux:** Containerele Docker pe macOS rulează într-un micro-VM Linux ușor. Spre deosebire de Linux nativ (`/dev/dri`), un container Linux pe Mac **nu** poate accesa hardware GPU-ul Apple M3 Pro (Metal/OpenGL). Orice fereastră 3D scoasă prin `XQuartz` sau `VNC` din container va rula pe **CPU (`llvmpipe` software rendering)**.
2. **Cum ocolești inteligent limitarea grafică (Arhitectura Split):**
   - **În container (Ubuntu 22.04 `arm64` + ROS 2 Humble):** rulezi compilarea C++20 (`colcon`), nodurile agenților, fizica **Gazebo Fortress/Harmonic în mod server headless** (`gz sim -s -r`, fără fereastră GUI) și puntea `ros-humble-foxglove-bridge`.
   - **Pe macOS nativ (cu accelerare Metal 60+ FPS):** rulezi **[Foxglove Studio](https://foxglove.dev/)** conectat prin WebSocket (`ws://localhost:8765`) pentru a vedea roboții 3D, razele LiDAR, arborii `/tf` și traiectoriile.
3. **Nu folosi Gazebo Classic (Gazebo 11) pe `arm64`:** Gazebo Classic e End-of-Life din ianuarie 2025 și îi lipsesc pachete binare `arm64` pe Ubuntu 22.04 în `packages.ros.org`. Folosește **Gazebo Fortress** (perechea oficială Humble în REP-2000) sau **Gazebo Harmonic** din repo-ul OSRF (`packages.osrfoundation.org`) + `ros-humble-ros-gz`.
4. **Capcana rețelei DDS Multicast pe macOS:** Chiar și cu `--net=host`, motoarele de containere de pe macOS nu rutează pachetele UDP multicast (`239.255.x.x`) direct în rețeaua fizică Wi-Fi/LAN spre robotul i.MX95.
   - *În interiorul aceluiași container / Docker Compose:* DDS merge direct.
   - *Spre robotul fizic i.MX95 în LAN:* vei folosi **unicast explicit** (FastDDS Discovery Server, CycloneDDS unicast peers pe IP, sau `zenoh-bridge-ros2dds` peste TCP).

---

## 2. Variantele fără Parallels (în ordinea testării)

| Variantă | Cum funcționează | Avantaje | Riscuri / Limitări |
| :--- | :--- | :--- | :--- |
| **V1 (Principală): OrbStack + Docker `ros:humble` + Gazebo Headless + Foxglove nativ** | OrbStack (înlocuitor rapid și ușor pt. Docker Desktop) rulează `arm64v8/ros:humble`; Gazebo rulează cu `-s` (server-only); vizualizarea e nativă în Foxglove pe Mac. | Paritate 1:1 `Dockerfile` cu containerul de pe i.MX95; zero poluare a macOS-ului; consum mic de RAM/baterie. | Senzorii bazați pe GPU rendering în Gazebo (ex. camere RGB de rezoluție mare) vor rula pe CPU (`--headless-rendering` cu `llvmpipe`) sau nu vor fi folosiți în container. |
| **V2 (Alternativă nativă Metal): RoboStack (`pixi`) pe macOS + Docker doar pt. deploy** | ROS 2 Humble + Gazebo Harmonic + RViz2 instalate nativ `osx-arm64` prin `pixi` (`robostack-humble`). Compilarea finală pt. robot se face tot în Docker. | Acces direct la GPU-ul M3 Pro fără virtualizare; `rviz2` și `gz sim` cu GUI nativ. | Diferențe subtile macOS (`clang`/libc++) vs. Linux (`gcc`/glibc) la compilarea C++20; unele pachete ROS 2 mai exotice pot lipsi din canalul conda. |
| **V3 (Hibrid pt. simulare grea): Dev în Docker pe Mac + Gazebo Server pe ROG Strix** | Scrii cod și testezi 2D pe Mac, dar când ai nevoie de Gazebo 3D cu camere/GPU, rulezi `gz sim -s` pe laptopul ROG Strix (Ubuntu 22.04 x86 + GTX 1650) în LAN. | Elimină complet limitarea OpenGL de pe Mac fără să te muți cu munca de pe MacBook. | Depinzi de al doilea laptop pornit în rețea doar la sesiunile grele de Gazebo 3D. |

---

## 3. Etapele Spike-ului și Criteriile de „Go / No-Go”

### Etapa 1 — Setup de bază containerizat (2–3 ore)
- Instalezi **OrbStack** (sau verifici Docker Desktop dacă îl ai deja, dar OrbStack e net superior la I/O bind-mount și rețea `localhost` pe Apple Silicon) și **Foxglove Studio** pe macOS.
- Construiești un `Dockerfile` minimal pornind de la `arm64v8/ros:humble-ros-base` (Ubuntu 22.04 `aarch64`) cu `colcon`, `ros-humble-foxglove-bridge` și `ros-humble-ros-gz` (Gazebo Fortress/Harmonic din repo-ul OSRF dacă e nevoie).
- **Criteriu Pass:** `colcon build` pe un nod C++20 minimal cu mount din workspace-ul macOS rulează în `< 5 sec`, iar Foxglove pe Mac vede topicurile publicate în container pe `ws://localhost:8765`.

### Etapa 2 — Testul de fizică Ackermann + LiDAR în Gazebo Headless (3–4 ore)
- Pornești `gz sim -s -r` (fără GUI) în container cu un model simplu Ackermann (`empatament = 0.179 m`) și un senzor LiDAR 2D.
- Verifici dacă LiDAR-ul din Gazebo Fortress/Harmonic cere context de randare (`--render-engine ogre` cu `Xvfb` + `LIBGL_ALWAYS_SOFTWARE=1`) și măsori **Real-Time Factor (RTF)** și încărcarea CPU la **1 robot**, **3 roboți** și **5 roboți**.
- **Criteriu Pass:**
  - La **2–3 roboți** cu LiDAR 2D: `RTF >= 0.7x` și flux `/scan` + `/tf` fluid în Foxglove.
  - Dacă la 5+ roboți `RTF` scade sub `0.5x`, se confirmă decizia arhitecturală: simulator 2D ușor pentru 5–10 agenți + Gazebo 3D doar pentru 2–3 agenți.

### Etapa 3 — Verificare de paritate cu pachetul de laborator (`sa_car_control`) (1–2 ore)
- Rulezi nodul de control bicicletă (`/cmd_vel`) din Lab4 în container și trimiți comenzi către modelul din Gazebo prin bridge-ul `ros_gz_bridge`.
- Planifici cum izolezi nodul de bridge serial UART (care există doar pe fizic, legat de STM32) față de interfața comună `/cmd_vel` (folosită atât în Sim, cât și pe Real).

### Etapa 4 — Documentarea deciziei în `DECIZII.md` (15 min)
- Notezi valorile exacte măsurate (`RTF` la 1/3/5 agenți, RAM, workaround-uri OpenGL/Xvfb descoperite) și îngheți mediul de lucru pentru *Walking Skeleton*-ul de până pe **5 decembrie 2026**.

---

## 4. Prompt pentru deschiderea unei conversații noi în workspace-ul `TalOS`

Copiază blocul de mai jos într-o conversație nouă deschisă în același folder (`/Users/adriandiaconescu/Desktop/TalOS`):

```markdown
# ROL ȘI CONTEXT
Ești ghid tehnic și partener de debugging (pair-programming mentor) pentru un spike de infrastructură de 1–2 zile aferent lucrării mele de licență.
Citește mai întâi fișierele `DECIZII.md` și `GHID_SPIKE_MEDIU.md` din acest workspace ca să ai tot contextul proiectului, constrângerile robotului fizic (NXP FRDM-i.MX95 ARM64, container ROS 2 Humble, cinematică Ackermann 0.179 m) și calendarul.

# REGULI DE LUCRU ÎN ACEASTĂ CONVERSAȚIE
1. **Fără Parallels Desktop:** Vreau să construiesc mediul local pe MacBook Pro M3 Pro (ARM64) bazat pe containere Linux (`OrbStack` / `Docker` cu Ubuntu 22.04 `arm64` + ROS 2 Humble + Gazebo headless + vizualizare nativă în Foxglove Studio pe macOS), păstrând `RoboStack (pixi)` sau rularea Gazebo remote pe laptopul ROG Strix (Ubuntu 22.04 x86 + GTX 1650) doar ca alternative de backup dacă ne lovim de un blocaj sever.
2. **Eu execut și decid, tu mă ghidezi pas cu pas:** Nu genera un proiect monolitic și nu scrie cod de producție al licenței. Mergem iterativ prin Etapele 1–4 din `GHID_SPIKE_MEDIU.md` — îmi dai câte un pas mic și verificabil odată, îmi explici *de ce* punem fiecare flag (mai ales la `ros_gz`, randare headless/Xvfb și rețea DDS), aștepți output-ul meu din terminal și depanăm împreună erorile reale.
3. **Verificare live:** Pentru pachete `apt` pe `ubuntu jammy arm64`, flag-uri Gazebo Fortress/Harmonic sau OrbStack, verifică documentația oficială live înainte să îmi recomanzi comenzi, ca să evităm pachete inexistente pe `arm64` (ex. Gazebo Classic).
4. **Închiderea spike-ului:** La finalul testelor, ajută-mă să actualizez secțiunea de mediu din `DECIZII.md` cu cifrele exacte măsurate (RTF la 1, 3 și 5 roboți, consum CPU/RAM, arhitectura aleasă) astfel încât să pot reveni în conversația strategică principală.

# START
După ce citești `DECIZII.md` și `GHID_SPIKE_MEDIU.md`, verifică scurt ce unelte am deja instalate pe Mac (Docker / OrbStack / Homebrew / Pixi / Foxglove) sau întreabă-mă, apoi propune primul pas concret din Etapa 1.
```
