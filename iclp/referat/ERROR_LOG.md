# AEGIS · Jurnal de erori pentru cerințele 5 și 6

## 001 · Eliberarea la expirare permite două șasiuri în aceeași zonă

**15 noiembrie 2026 · defect injectat și corecție verificate.** Predicția din analiza Red Team era că arbitrul îl poate autoriza pe B cât timp A încă traversează. Starea fizică și tabela arbitrului sunt observate separat. În configurația cu defect se verifică doar `PhysicalExclusion`, pentru a vedea inclusiv a doua intrare. [Predicția înaintea rulării, §4](../../RED_TEAM_FOLLOWUP.md) · [Configurația cu defect](../spec/ExpiryBug.cfg)

| Stare TLC | Eveniment observat în Z1 | Poziția fizică A / B | Fază, titular, generație |
|---|---|---|---|
| 4 | A trece linia | în zonă / înainte | OCCUPIED, A, 1 |
| 5 | B cere Z1 | în zonă / înainte | OCCUPIED, A, 1 |
| 6 | Expiră generația 1 | în zonă / înainte | FREE, nimeni, 1 |
| 7 | B primește generația 2 | în zonă / înainte | RESERVED, B, 2 |
| 8 | B trece linia | în zonă / în zonă | OCCUPIED, B, 2 |

**Diagnostic TLC 2.19.** `Invariant PhysicalExclusion is violated.` În starea 8, `Occupants("Z1") = {"A","B"}`. TLC a ieșit cu codul 12. Urma conține stările inițiale, tokenurile, generațiile și pozițiile la fiecare pas. [Ieșire TLC integrală](../spec/counterexample_expiry.txt)

**Cauză și remediere.** Ramura defectă a lui `Expire` trecea direct din `OCCUPIED` în `FREE`. Corecția păstrează titularul și generația, marcând grantul expirat. Eliberarea urmează ieșirii întregului șasiu și livrării confirmării potrivite. Pentru o rezervare încă înaintea liniei, `Reclaim` cere invalidarea prealabilă a tokenului local. [Algoritm și invariante](../spec/AEGIS.tla)

**Comparație IA–instrument și regresie.** TLC a confirmat secvența anticipată și a identificat starea exactă a coliziunii. Configurația corectată a verificat cele cinci invariante, absența blocajelor neterminale și cele două proprietăți temporale sub ipotezele de echitate. Cod 0, 1.617 stări generate, 663 distincte, adâncime 13. Pentru reproducere se folosesc comenzile din plan. Replay-urile cu aserțiuni C++20/TSan și Rust/Loom sunt programate după aprobarea limbajelor. [Rerulare TLC](../spec/corrected_tlc.txt) · [Protocol de reproducere](../PLAN_AEGIS.md)

## 002 · E1 · Predicții înaintea probelor din 23 noiembrie 2026

**Model IA folosit:** Codex, `gpt-6.2-sol`. Intrare: cererea E1, contractul E0 acceptat, matricea T01–T12 și verdictul arhitectural. Predicțiile au fost consemnate înaintea compilării și execuției E1. [Contract](../CONTRACT_E0.md)

- **Controlul T06.** Injecția sub același mutex eliberează înregistrarea lui A la expirare. Harness-ul va păstra poziția fizică a lui A în Z1 și va observa B intrând pe generația 2. Oracolul va raporta exact A și B în Z1 și procesul va returna 12. Predicția pentru TSan este zero diagnostice de data race, inclusiv în controlul T06.
- **Regula corectată, T01–T05 și T07–T12.** Aștept toate probele cu cod 0 în build-ul standard și în cel instrumentat. În T07 B ar trebui refuzat înainte și după ieșirea fizică a lui A, până la livrarea confirmării. În T04 sunt admise exact cele două rezultate ale ordinii dintre autorizare și expirare. Istoricele T12 ar trebui să admită o ordine conformă contractului și precedenței reale, inclusiv snapshotul care vede un efect înaintea răspunsului.
- **Izolarea mutației.** Compilarea interfeței de injecție cu headerul de producție ar trebui să eșueze cu diagnosticul de constructor indisponibil. Aceeași interfață ar trebui să compileze cu macro-ul dedicat build-ului de test.

### Rezultate finale E1

| Probă | Rezultat protocol sau compilator | Diagnostic TSan |
|---|---|---|
| T06, ramura injectată | Cod 12 în ambele build-uri. În starea 6 tabela declară Z1 liberă, iar A rămâne în zonă. În starea 7 B primește generația 2. În starea 8 aserțiunea emite `PhysicalExclusion zone=Z1 occupants=A,B count=2`. [Standard](e1-2026-11-23/standard/expiry-control.log) · [Instrumentat](e1-2026-11-23/tsan/expiry-control.log) | Zero diagnostice. |
| T01–T05 și T07–T12, regula corectată | Cod 0 în ambele build-uri. În T07 expirarea ocupării păstrează A și generația. B primește grant doar după confirmare. T04 acceptă ambele ordini forțate. În fiecare build, cele 32 de curse libere au fost câștigate de expirare pe acest host. T12 a găsit o ordine validă pentru toate cele 33 de istorice și a respins istoricele contrafăcute. [Standard](e1-2026-11-23/standard/contract.log) · [Instrumentat](e1-2026-11-23/tsan/contract.log) | Zero diagnostice. [Rezumat TSan](e1-2026-11-23/tsan/tsan-result.txt) |
| Interfața injecției | Compilatorul a acceptat aceeași sursă cu macro-ul testului, cod 0. Cu headerul de producție a emis `no member named 'TestFault' in 'aegis::ReservationManager'`, cod 1. [Producție](e1-2026-11-23/standard/injection-production-api.log) · [Test](e1-2026-11-23/standard/injection-test-api.log) | Proba verifică interfața la compilare. |

**Corecție și concluzie.** Ramura de producție marchează `expired` și păstrează zona `Occupied` până la livrarea confirmării pentru traversarea curentă. Controlul mută numai înregistrarea zonei în `Free`, sub același mutex. Rezultatele confirmă predicția IA privind cele două șasiuri. Defectul este o încălcare a protocolului sincronizat, detectată de oracolul fizic. TSan verifică accesările concurente executate. După prima probă, barierele T12 au fost mutate după marcarea invocărilor pentru a garanta suprapunerea intervalelor, iar suitele au fost repetate integral. [Predare E1](EXECUTION_STATUS.md#e1--predare-pentru-review-din-23-noiembrie-2026)

## 003 · E2 · Predicții înaintea probelor din 24 noiembrie 2026

**Model IA folosit** Codex, `gpt-6.2-sol`. Intrările sunt cererea E2, contractul acceptat, T01–T12 și dovezile E1. Predicțiile sunt înregistrate înaintea compilării și testelor Rust.

- Rust standard va reproduce refuzurile și stările contractuale din E1. În T06 injecția va lăsa șasiul lui A în Z1 când tabela devine liberă. B va primi generația 2 și oracolul va observa ambii ocupanți. În T07 B va trece de la refuz la grant după ieșirea lui A și livrarea confirmării curente.
- Loom va folosi același arbitru și aceleași tranziții. T04 va admite rezultatele celor două ordini, iar în T12 fiecare istoric observat va avea o ordine martor conformă cu precedența reală. Replay-urile instrumentate vor păstra aceleași rezultate fizice ca testele standard.
- După `cargo fmt`, implementarea de producție trebuie să aibă cel mult 299 de linii. Voi măsura separat testele și totalul.

### Rezultate E2

| Probă | Rezultat observat |
|---|---|
| Rust standard, configurația corectată | 11 trecute, cod 0. T04 a trecut ambele ordini forțate. Cele 32 de curse libere din această rulare au fost câștigate de trecere. T12 a produs 33 de istorice cu ordine martor, inclusiv citirea după commit și înaintea răspunsului clientului. [Log](e2-2026-11-24/standard/contract.log) |
| T06, expirare defectă | La starea 6 tabela declară Z1 liberă cu A încă prezent. La starea 8 oracolul fizic semnalează exact A și B în Z1, iar tabela îl indică pe B cu generația 2. Testul Rust trece când observă exact această încălcare. CLI-ul de test Rust a dat cod 0, iar harness-ul E1 a dat codul 12 pentru aceeași observație. [Rust standard](e2-2026-11-24/standard/expiry-control.log) · [Loom](e2-2026-11-24/loom/loom.log) · [Comparație](e2-2026-11-24/comparison.log) |
| T07, corecție | B rămâne pendinte pe durata ocupării și după ieșirea fizică. O confirmare pe generație greșită păstrează starea. Confirmarea generației curente permite grantul B2. Oracolul verifică exclusivitatea și acordul cu tabela după pașii replay-ului. [Rust standard](e2-2026-11-24/standard/contract.log) · [Loom](e2-2026-11-24/loom/loom.log) |
| Loom 0.7.3 | 4 teste trecute, cod 0. T04 a observat ambele ordini în 60 de execuții. T06 și T07 au trecut fiecare în 5. T12 a verificat 3.009 execuții pentru fiecare dintre grant, autorizare, livrare și recuperarea atomică, plus 13 pentru răspunsul întârziat. Total 12.119 execuții, cu maximum două preempțiuni. [Log](e2-2026-11-24/loom/loom.log) |
| Izolarea mutației | Sursa de control care apelează metoda din build-ul fără feature a primit `rustc E0599` și cod 1, în acord cu așteptarea. Feature-ul explicit `test-fault` permite injecția și replay-ul. [Diagnostic](e2-2026-11-24/standard/injection-production-api.log) |
| Dimensiune | Prima variantă care a trecut formatarea avea 370 de linii. Simplificarea reprezentării și a gărzii tranzițiilor a redus-o la 299. Verificarea finală `cargo fmt --check` a dat cod 0 în ambele configurații. [Măsurare inițială](e2-2026-11-24/initial-format.log) · [Numărătoare finală](e2-2026-11-24/standard/lines.txt) |

**Remedieri locale.** Prima formatare a semnalat că `gen` este cuvânt rezervat în ediția Rust 2024. Câmpul a devenit `generation`. Rezolvarea inițială a dependenței în sandbox a eșuat la DNS, cu cod Cargo 101. Generarea lockfile-ului și descărcarea permisă au reușit cu cod 0. Rulările finale au folosit cache-ul local și lockfile-ul. Loom a încheiat explorările planificate, astfel că fallback-ul Go a rămas neactivat. [Lockfile](e2-2026-11-24/dependency-lock.log) · [Descărcare](e2-2026-11-24/dependency-fetch.log)

**Concluzie.** Predicția IA privind perechea de ocupanți și remedierea prin confirmarea curentă a fost confirmată în ambele configurații Rust. Comparația cu E1 distinge încălcarea de protocol, detectată de oracolul fizic, de verificarea ordinii apelurilor și a sincronizării, testată cu Loom în limitele declarate. [Raport E2](EXECUTION_STATUS.md#e2--predare-pentru-review-din-24-noiembrie-2026)

## 004 · E2 · Remedierea izolării T06

**Predicții înaintea rerulării.** Codex, `gpt-6.2-sol`, a folosit raportul de review și contractul E0 §5. În predarea inițială, review-ul a compilat cu succes clientul de injecție împotriva bibliotecii release cu toate feature-urile. După mutarea injecției sub `cfg(test)`, aștept cod 0 la ambele build-uri de bibliotecă și cod 1 cu E0599 la ambele compilări ale aceluiași client extern. Aștept în continuare doi ocupanți în Z1 la T06 standard și Loom, trecerea suitei corectate și cel mult 299 de linii de producție după formatare. [Reproducerea arhitectului](review-e2-2026-11-24/release-api.log)

### Rezultatele remedierii

- **Cauză și corecție.** Feature-ul public `test-fault` activa o metodă de injecție în biblioteca obișnuită. Am eliminat feature-ul și metoda. Starea și ramura de injecție sunt compilate sub `cfg(test)`, iar testul T06 folosește acces privat la aceeași tranziție `advance_to`. [Nucleu](../rust_shield/src/lib.rs) · [Test unitar](../rust_shield/tests/unit/expiry_fault.rs)
- **Probe externe.** Ambele biblioteci s-au construit cu cod 0. Clientul extern din review a fost reprodus octet cu octet. Împotriva bibliotecii implicite și a celei release cu `--all-features`, compilatorul a dat cod 1 și `E0599: no method named enable_expiry_fault`. T07 a trecut și cu biblioteca release. [Client](e2-remediation-2026-11-24/standard/fault_api.rs) · [Diagnostic implicit](e2-remediation-2026-11-24/standard/injection-production-api.log) · [Diagnostic release](e2-remediation-2026-11-24/standard/injection-release-all-features-api.log) · [T07 release](e2-remediation-2026-11-24/standard/release-corrected-replay.log)
- **Regresie.** Suita standard a trecut cele 11 scenarii corectate. Testul unitar T06 a constatat în ambele moduri A și B simultan în Z1, iar procesul a returnat 0 pentru controlul negativ așteptat. În Loom au fost terminate 12.119 execuții, inclusiv 5 pentru T06. Numărătoarea după formatare este 299 producție, 1.146 teste și 1.445 total. [Standard](e2-remediation-2026-11-24/standard/contract.log) · [T06 standard](e2-remediation-2026-11-24/standard/expiry-control.log) · [Loom](e2-remediation-2026-11-24/loom/loom.log) · [T06 Loom](e2-remediation-2026-11-24/loom/expiry-control.log) · [Verificare](e2-remediation-2026-11-24/verification.log)

## 005 · E3 · Reproducerea înainte de predare

**Predicții consemnate înainte de rulări, 24 noiembrie 2026.** Codex (`gpt-6.2-sol`) a folosit contractul acceptat și dovezile E0–E2. Aștept TLC 12 cu doi ocupanți în starea 8 și TLC 0 cu 663 de stări distincte pentru corecție. Pentru C++ standard și TSan, aștept 11 scenarii corectate trecute, T06 cu cod 12 și zero diagnostice TSan. Pentru Rust, aștept cele 11 scenarii corectate, T07 release trecut, ambele probe externe respinse cu E0599 și T06 detectat în testul unitar standard și Loom. Intercalările observate în cursele libere pot varia. [Contract](../CONTRACT_E0.md)

### Rezultatele reproducerii E3

- **TLC.** Defectul a dat codul 12 la starea 8. Configurația corectată a dat 0 și 663 de stări distincte. Prima rulare a eșuat cu două coduri 255 deoarece JVM nu a putut deschide socketul RMI local în sandbox. Repetarea cu permisiunea necesară a produs logurile finale. [Tentativa inițială](e3-2026-11-24/tlc-sandbox/ExpiryBug.log) · [Rularea finală](e3-2026-11-24/tlc-command.log)
- **C++20 și TSan.** Cele 11 scenarii corectate au trecut cu cod 0 în ambele build-uri. T06 a găsit A și B simultan în Z1 și a returnat codul așteptat 12. Defectul este o decizie sincronizată greșită. TSan nu a emis diagnostice la accesările executate. [Control T06](e3-2026-11-24/cpp-tsan/expiry-control.log) · [Rezultat TSan](e3-2026-11-24/cpp-tsan/tsan-result.txt)
- **Rust standard, release și Loom.** Suitele complete standard și release au avut câte 11 teste trecute. Ambele build-uri de bibliotecă și testul T07 release au avut cod 0. Clientul extern a primit E0599 și cod 1 împotriva ambelor biblioteci. T06 a observat cei doi ocupanți în toate modurile. Prima comandă suplimentară T06 release a inclus un delimitator `--` duplicat. Testul a trecut, iar runnerul a capturat urma. Am refăcut rularea release cu argumentele corectate și am confirmat linia `occupants=A,B count=2`. Loom a încheiat 12.119 execuții cu limitele consemnate în raport. [Probe externe](e3-2026-11-24/rust-standard/injection-release-all-features-api.log) · [Control release final](e3-2026-11-24/rust-release/expiry-control.log) · [T06 Loom](e3-2026-11-24/rust-loom/expiry-control.log)
- **Concluzie.** Rulările curate au reconfirmat predicțiile de protocol. T07 conservă zona ocupată până la livrarea confirmării complete și curente. Proba CMake a verificat reutilizarea sursei originale pentru aceeași secvență. [Comparație](e3-2026-11-24/comparison.log) · [Predare E3](EXECUTION_STATUS.md#e3--predare-pentru-review)
