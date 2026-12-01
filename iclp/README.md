# AEGIS (`TalOS/iclp`) — Proiect Opțional ICLP (PlusCal/TLA+ → C++20 + Rust Sincron)

**Regulă strictă de izolare pentru Arhitectul & Executantul Codex (`gpt-6-astra` / `gpt-6.1-sol`):**  
Proiectul formal poartă numele **AEGIS** (nucleul de siguranță al sistemului **TalOS**). Această conversație planifică și editează **exclusiv** fișiere din `TalOS/iclp/`. Nu modifica cod din `thesis/`, `workspace/` sau documentele strategice din rădăcina `TalOS/`.

## Decizii blocate (conform `../DECIZII.md`)

- **Guvernanță (`Q1`):** Arhitectură și specificație formală conduse de **`gpt-6-astra`**, implementare și teste C++20/Rust executate cu **`gpt-6.1-sol`** în Codex (protejând integral quota Antigravity `Opus 5.5` pentru **TalOS**).
- **Prioritate calendar (`1A`):** Primul obiectiv este **go/no-go pe 20 noiembrie 2026** (specificație `PlusCal/TLA+` pentru 2 agenți verificată cu `TLC` + urma salvată a defectului injectat + rerulare după corecție), înainte de sprintul 21 nov – 5 dec pentru simulatorul 2D din `TalOS`.
- **Modelul de resurse (`2B`):** Mulțime mică și discretă de **zone de conflict ($Z_1 \dots Z_K$)** — **K = 2 zone și 2 agenți** pentru go/no-go (maxim 4 ulterior), achiziție în ordine canonică.
- **Semantica lease-ului & structura PlusCal (`v0.3.1`, post-Red-Team ① & §4):**
  - **Separare obligatorie stare fizică vs. tabelă arbitru:** pe agent se păstrează separat `pos[a] ∈ {before_line, in_zone, exited}` (plus `req[a]`, `token[a] = (zone, gen)`), iar pe zonă se păstrează `phase[z] ∈ {FREE, RESERVED, OCCUPIED}`, `holder[z]`, `gen[z]`, `expired[z]` (plus mesajele în așteptare cu `(agent, zone, gen)` și număr finit de cereri/generații pentru testul `TLC`). Ocupanții fizici se deduc **exclusiv** din `pos[a]`, astfel încât eliberarea greșită în tabelă nu șterge dovada că agentul A este încă în zonă.
  - **Tranziții:** Cerere → acordare pe zonă liberă (`RESERVED`) → trecerea liniei de oprire cu token curent valid și angajare atomică în `OCCUPIED` → ieșire fizică → livrarea confirmării potrivite generației și eliberare. Expirarea (`RESERVED` → `FREE`) se poate face **doar după invalidarea tokenului local înaintea liniei**; în `OCCUPIED`, expirarea păstrează titularul. O confirmare veche nu modifică grantul curent.
  - **Invariante `TLC`:** domenii, cel mult un ocupant fizic pe zonă (`#{a : pos[a] = in_zone /\ req[a] = z} ≤ 1`), concordanța ocupanților fizici cu `phase[z] = OCCUPIED` și `holder[z] = a`, plus progres temporal condiționat de ieșirea titularului, livrarea confirmării și servirea cererii.
- **Defectul injectat principal (cerința 6):** „eliberează la expirare” (expirarea eliberează tabela arbitrului fără să țină cont de `pos[a] = in_zone` → urma TLC: `A intră → expiră → B primește → B intră cu A încă prezent`) → contraexemplu salvat → corecție → rerulare curată cu toate invariantele active. Aceeași urmă se redă în C++20 (TSan) și Rust (Loom cu ceas logic avansat explicit; arbitrul serializat sub mutex).
- **Perechea de limbaje (`Opțiunea 1`):**
  1. **C++20 pur (`cpp_shield/`):** `std::jthread`, atomics/mutexes, **zero dependențe ROS 2** în nucleul `ReservationManager` (`no rclcpp`), testat dinamic cu Clang `ThreadSanitizer` (`-fsanitize=thread`). Aceste fișiere vor fi reutilizate 1:1 de nodul ROS 2 `safety_shield` din **TalOS**.
  2. **Rust strict sincron (`rust_shield/`):** `< 300` linii folosind exclusiv `std::thread`, `std::sync::mpsc`, `Arc<Mutex<T>>` (fără `tokio` sau `async`/`await`), verificat static de `rustc` (`Send`/`Sync`) și exhaustiv prin permutări cu `Loom`. *(Fallback limitat la 2 ore: `Go` + `go test -race`.)*
- **Cerințele 5 & 6 din enunț (`referat/`):** Jurnalizarea fiecărei erori prinse de `TLC`, `ThreadSanitizer`, `rustc` și `Loom` + comparația cu tool-ul IA.

## Structura sub-folderelor

- `PLAN_AEGIS.md` *(de creat la inițializarea Codex)* — Planul tehnic și pașii de execuție AEGIS.
- `spec/` — Specificații `.tla` / PlusCal și fișiere `.cfg` pentru model-checker-ul `TLC` (+ urma contraexemplului).
- `cpp_shield/` — Clasa pur C++20 `ReservationManager` + teste multi-thread compilabile cu `-fsanitize=thread`.
- `rust_shield/` — Crate Rust sincron + teste de permutare `loom`.
- `referat/` — Jurnalul erorilor, log-urile comparative AI (`C++20` vs `Rust`) și schița referatului final.
