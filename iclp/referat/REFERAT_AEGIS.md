# AEGIS Rezervarea concurentă a zonelor de conflict

**Adrian Diaconescu · ICLP · Proiect opțional, varianta B · 24 noiembrie 2026**

AEGIS arbitrează accesul mai multor roboți la zone de conflict. Grantul rezervă zona pentru un agent și o generație. Robotul poate trece linia de oprire numai după ce arbitrul validează grantul prin `try_cross`, înainte de expirare. După autorizare, zona rămâne angajată până la confirmarea ieșirii întregului șasiu. Modelul PlusCal/TLA+, implementările C++20 și Rust și probele lor arată că eliberarea unei zone ocupate doar pentru că a expirat grantul poate permite intrarea celui de-al doilea robot. [Contract](../CONTRACT_E0.md) · [Dovezi finale](EXECUTION_STATUS.md#e3--predare-pentru-review)

Proiectul urmează varianta B, idee proprie. Enunțul semnat de Ioana Leuștean și Bogdan Macovei cere un model verificat, două implementări generate cu sprijin IA, probe pentru fiecare și un exemplu de defect detectat și remediat. Punctul despre defect și corecție apare ca (7) în PDF, la pagina 2, și ca (6) în transcriere. C++20 și Rust sincron sunt perechea aleasă pentru AEGIS, conform precizării consemnate pentru propunerile proprii. [Referința la enunțul ICLP](EXECUTION_STATUS.md#enunț-și-trasabilitatea-evaluării) · [Deciziile proiectului](../../DECIZII.md)

## 1 Modelarea în PlusCal și TLA+

Starea fizică este reprezentată prin poziția șasiului și zona sa de traversare. Arbitrul păstrează separat faza zonei, titularul, generația și marcajul de expirare. `PhysicalExclusion` numără ocupanții din poziții, astfel că o modificare greșită a tabelei nu poate șterge prezența fizică a unui robot. Modelul include doi agenți, două zone, o cerere per agent și cel mult două generații pe zonă. După ieșire, două copii ale confirmării pot fi livrate în orice ordine. [Modelul și traducerea](../spec/AEGIS.tla)

| Acțiune PlusCal | Regulă și corespondent în cod |
|---|---|
| `Request`, `Grant` | Agentul cere o zonă. Arbitrul alocă următoarea generație numai dacă zona este liberă. Apeluri `request`, `try_grant`. |
| `Cross` | Modelul schimbă atomic poziția și tabela. În implementări, `try_cross` comite ocuparea și autorizează mișcarea, apoi `observe_entry` înregistrează intrarea efectivă. |
| `Expire`, `Reclaim` | Înaintea autorizării, arbitrul invalidează tokenul și recuperează zona. După autorizare, expirarea marchează grantul. Apelul atomic `advance_to` aplică regula tuturor termenelor scadente. |
| `Leave`, `Deliver` | `observe_exit` înregistrează degajarea șasiului și produce confirmarea. `deliver` eliberează pentru tripletul curent, pe baza ieșirii înregistrate. |

Cu `ReleaseOnExpiry=TRUE`, TLC a găsit încălcarea exclusivității fizice la starea 8. Cu valoarea `FALSE`, a parcurs 1.617 stări generate, dintre care 663 distincte, cu adâncime 13. A verificat domeniile, consistența tabelei, exclusivitatea fizică, acordul ocupantului cu grantul și justificarea păstrării ocupării. `Service` și `Clearance` au trecut sub echitate slabă pentru servire, trecere, ieșire, recuperare și livrare. Progresul practic cere ieșirea titularului, livrarea confirmării, servirea cererilor și generație disponibilă. [Configurații TLC](../spec/ExpiryBug.cfg) · [Corecție](../spec/Correct.cfg) · [Rezultatul E3](e3-2026-11-24/tlc/Correct.log)

**Concluzia modelării.** Separarea poziției fizice de tabelă a făcut defectul observabil. În modelul finit corectat, o rezervare înaintea liniei este recuperabilă la expirare, iar o zonă angajată rămâne protejată pe durata întârzierilor fizice sau de livrare.

## 2 Folosirea IA pentru generarea codului

Analiza Red Team a formulat înaintea rulării secvența „A intră, grantul expiră, B primește grant și intră cu A încă prezent”. TLC a identificat starea exactă în care predicția devine încălcare. În E0, Codex a primit specificația și a construit contractul și matricea T01–T12, cu diferențele dintre model și API. În E1 și E2, Codex `gpt-6.2-sol` a generat nucleele și testele pe baza modelului și a contractului acceptat. Intrările au inclus acțiunile PlusCal, semnăturile API, regulile de timp, traseul contraexemplului și rezultatele observabile cerute. Review-urile au verificat contractul și au recompilat implementările. [Ipoteza Red Team](../../RED_TEAM_FOLLOWUP.md#4-gono-go-la-20-noiembrie--structura-pluscal) · [Matricea de acceptare](../CONTRACT_E0.md#5-matrice-de-acceptare) · [Jurnalul interacțiunii cu IA](ERROR_LOG.md)

Un exemplu de corecție după generare a fost izolarea T06 în Rust. Varianta inițială folosea feature-ul public `test-fault`. Review-ul a compilat un client extern care apela `enable_expiry_fault` împotriva bibliotecii construite cu `--release --all-features`. Compilarea a reușit, confirmând că interfața de test era accesibilă consumatorului. Remedierea a eliminat feature-ul și metoda publică și a mutat câmpul, ramura și activarea injecției sub `cfg(test)`. [Proba inițială](review-e2-2026-11-24/release-api.log) · [Revizuirea acceptată](EXECUTION_STATUS.md#verdict-final-e2)

**Concluzia folosirii IA.** Contractul și predicțiile explicite au dat criterii de verificare pentru codul generat. Experimentul cu un client extern a completat testele de comportament prin verificarea efectivă a interfeței livrate.

## 3 Implementarea în C++20 și Rust

În C++20, `aegis::ReservationManager` serializează tranzițiile și snapshoturile sub un mutex. Harness-ul folosește `std::jthread`, bariere și sincronizarea răspunsurilor pentru intercalări controlate. `RoundRobinDispatcher` parcurge agenții în rotație și are un singur proprietar. Varianta cu defect se compilează separat cu `AEGIS_TEST_EXPIRY_FAULT`. Sursa care încearcă să apeleze constructorul de injecție este respinsă când folosește interfața de producție. [API C++20](../cpp_shield/reservation_manager.hpp) · [Tranziții](../cpp_shield/reservation_manager.cpp) · [Control compilator C++](e3-2026-11-24/cpp-standard/injection-production-api.log)

În Rust, proprietarul `Arbiter` pornește un fir dedicat. Clienții trimit comenzi prin `mpsc` și așteaptă răspunsul sincron. Starea este în `Arc<Mutex<_>>`, iar răspunsul se trimite după deblocare. `cfg(loom)` selectează primitivele instrumentate pentru aceleași tranziții. T06 activează ramura defectă în testul unitar. Testele corectate folosesc biblioteca obișnuită. După `cargo fmt --check`, sursa are 299 de linii de producție, 1.146 de test și 1.445 în total. [Nucleul Rust](../rust_shield/src/lib.rs) · [T06 unitar](../rust_shield/tests/unit/expiry_fault.rs) · [Numărătoare](e3-2026-11-24/rust-standard/lines.txt)

Cele două implementări folosesc un ceas logic numeric, verifică overflow-ul și pot refolosi un agent după confirmare și rearmare. Modelul de 663 de stări are o singură cerere per agent și un eveniment abstract de expirare. Cazurile extinse au probe dedicate de API, inclusiv confirmarea veche dintr-o generație anterioară și avansul atomic peste mai multe termene. Intervalul dintre autorizare și deplasare este tratat conservator prin păstrarea zonei. [Contract și matrice](../CONTRACT_E0.md) · [Teste C++](../cpp_shield/tests/contract_tests.cpp) · [Teste Rust](../rust_shield/tests/contract.rs)

**Concluzia implementării.** Cele două nuclee au același ciclu observabil al grantului și pot respinge o confirmare întârziată după reutilizarea agentului. Punctul de angajare este decizia de traversare validată sub mutex. Observațiile fizice vin din mediul de execuție.

## 4 Testarea și compararea celor două replay-uri

| Probă | PlusCal/TLC | C++20 | Rust |
|---|---|---|---|
| T06, expirare defectă | Starea 4 îl are pe A în Z1. La starea 6 tabela eliberează Z1. La 7 B primește generația 2. La 8 B intră când A este încă acolo. TLC detectează `PhysicalExclusion`, cod 12. [Urma](e3-2026-11-24/tlc/ExpiryBug.log) | Harness-ul vede A în zona eliberată și A+B după intrarea lui B. Aserțiunea dă cod 12 în standard și TSan. [Control](e3-2026-11-24/cpp-tsan/expiry-control.log) | Oracolul verifică aceeași pereche în Z1 în standard, release unitar și Loom. Testul Rust are cod 0 fiindcă încălcarea exactă este rezultatul așteptat al controlului. [Control Loom](e3-2026-11-24/rust-loom/expiry-control.log) |
| T07, expirare corectată | `Expire` păstrează titularul și generația unui `OCCUPIED`. `Leave` schimbă poziția și creează confirmarea. Numai `Deliver` cu tripletul potrivit permite din nou `Grant` în Z1. TLC verifică proprietățile în întregul spațiu finit. [Rezultat](e3-2026-11-24/tlc/Correct.log) | B rămâne pendinte la expirare, cât A e oprit și după ieșirea fizică. După confirmarea lui A, B primește generația 2. Oracolul verifică acordul fizic cu tabela în replay. [Suită](e3-2026-11-24/cpp-standard/contract.log) | Aceleași refuzuri și grant B2 după confirmarea curentă. Confirmarea pe generație greșită păstrează starea. Replay-ul trece și cu biblioteca release construită cu toate feature-urile. [Release](e3-2026-11-24/rust-standard/release-corrected-replay.log) |

| Instrument | Rezultat și domeniul verificării |
|---|---|
| TLC 2.19 | Contraexemplu complet pentru defect și rezultat curat pentru cele cinci invariante și două proprietăți temporale ale modelului finit. Echitatea privește progresul, iar stările modelate nu includ ceas numeric, reutilizare sau adaptorul fizic. |
| Aserțiunile și oracolul independent | În ambele limbaje, verifică pozițiile simulate, deciziile și snapshoturile. T12 a găsit câte 33 de istorice linearizabile în suitele standard. Aceste istorice acoperă operațiile rulate, inclusiv snapshotul care vede efectul unei comenzi înainte de răspuns. |
| ThreadSanitizer | A raportat zero diagnostice în cele două procese E3 instrumentate. T06 a încălcat regula de eliberare deși accesul la tabelă a fost serializat. TSan verifică accesările concurente executate, iar oracolul detectează efectul semantic. |
| `rustc` și Cargo | Compilarea verifică tipurile și contractele `Send` cerute de fire și mesaje. După remediere, build-ul implicit și `release --all-features` au cod 0. Același client extern a primit E0599 și cod 1 cu ambele biblioteci. T07 release confirmă regula corectată în execuție. [Implicit](e3-2026-11-24/rust-standard/injection-production-api.log) · [Release](e3-2026-11-24/rust-standard/injection-release-all-features-api.log) |
| Loom 0.7.3 | 12.119 execuții în opt scenarii. T04 observă ambele ordini, T06 reproduce încălcarea, T07 verifică eliberarea corectă, iar T12 verifică precedența și snapshoturile. Limite per model de 4 fire, 2 preempțiuni și 10.000 de ramuri per execuție. [Integrare Loom](e3-2026-11-24/rust-loom/loom.log) · [T06 Loom](e3-2026-11-24/rust-loom/expiry-control.log) |

**Concluzia testării.** T06 și T07 au rezultate concordante în model și în cele două limbaje. Corecția păstrează exclusivitatea în modelul finit și în probele implementărilor. Garanțiile privind poziția, oprirea și confirmarea pe robot depind de adaptor. Rezultatele rămân limitate la spațiul abstract și la execuțiile testate, fără o demonstrație formală de rafinare a nucleelor.

## 5 Reutilizarea nucleului C++ în TalOS

### Compilarea 1:1

În `workspace/src/safety_shield`, proiectul prevede ca `FindAegisCore.cmake` să rezolve `AEGIS_CORE_DIR`. Nativ, calea relativă la pachet este `../../../iclp/cpp_shield`. În container, `/aegis_core` este mount-ul read-only al aceluiași director. Detectorul descris în planul TalOS trebuie ajustat la layout-ul livrat. Headerul este `reservation_manager.hpp` direct în rădăcina nucleului. Verifică existența headerului și a fișierului `.cpp`. Compilează fișierul `.cpp` direct din acel director și adaugă directorul la calea de includere. Publică modul activ prin `/talos/shield/status`. Modul `PASSTHROUGH` din plan semnalează explicit absența arbitrului AEGIS. [Planul TalOS, R-DEP-1–4](../../thesis/ARCHITECTURE_AND_PLAN.md) · [Fișierele nucleului](../cpp_shield/reservation_manager.hpp)

În CMake, după rezolvarea căii și oricând este selectat modul AEGIS, ținta poate fi definită astfel. Adaptorul include `"reservation_manager.hpp"` și leagă `aegis_core`. Toate unitățile din adaptor și nucleu se compilează cu interfața de producție, cu macro-ul de test absent.

```cmake
find_package(Threads REQUIRED)
add_library(aegis_core STATIC "${AEGIS_CORE_DIR}/reservation_manager.cpp")
target_compile_features(aegis_core PUBLIC cxx_std_20)
target_include_directories(aegis_core PUBLIC "${AEGIS_CORE_DIR}")
target_link_libraries(aegis_core PUBLIC Threads::Threads)
```

Proba CMake din E3 a compilat sursa direct din directorul ICLP și a exercitat autorizarea, expirarea în ocupare, ieșirea, livrarea și servirea următoarei cereri. [Proba de integrare](e3-2026-11-24/adapter-smoke/CMakeLists.txt) · [Rezultate](e3-2026-11-24/adapter-smoke/exit-codes.txt)

### Responsabilitățile adaptorului

1. **Inițializare și timp.** Creează un arbitru pentru ID-urile configurate numai după ce sunt confirmate pozițiile inițiale înaintea liniilor și zonele libere. Folosește un ceas monoton comun pentru tick și TTL. Rulează `advance_to(t)` înaintea autorizărilor pentru t. Planul TalOS folosește 50 Hz, la care 150 de tick-uri înseamnă 3 s.
2. **Cereri și servire.** Apelează `request(a,z)` pentru o zonă. Un singur proprietar conduce `RoundRobinDispatcher::serve_round(ttl)` după cereri și după orice eliberare, inclusiv recuperarea unei rezervări la expirare. Continuă servirea cât există cereri eligibile și livrează granturile returnate. Pentru un traseu cu mai multe zone, solicită următoarea zonă în ordinea convenită după închiderea ciclului curent. Orice politică TalOS care înlocuiește rotația trebuie să justifice condiția de servire.
3. **Comandă și intrare.** La linia de oprire, numai succesul `try_cross(lease,t)` autorizează o trecere. La refuz se aplică oprirea conform adaptorului. Grantul primit și snapshotul oferă stare pentru înregistrare și decizie. Corelează măsurătoarea efectivă a intrării cu permitul și apelează în ordine `observe_entry(lease)`. Publică pe `/talos/cmd_applied` comanda aplicată, pe baza `/talos/cmd_policy` și a deciziei.
4. **Ieșire, livrare și rearmare.** Determină degajarea zonei de spatele șasiului din poziție și geometria amprentei. După observația validă, transmite `observe_exit(lease)`, apoi apelează `deliver(ack)` la recepția confirmării. `rearm(lease)` cere confirmarea livrată și poziția înaintea liniei pentru ciclul următor. La lipsa unei observații sau confirmări, zona rămâne angajată. La repornire, contractul cere golirea mesajelor vechi și reverificarea pozițiilor înaintea unui arbitru nou. [Contractul adaptorului](../CONTRACT_E0.md#3-timp-observații-și-concurență) · [Interfețele TalOS](../../thesis/ARCHITECTURE_AND_PLAN.md)

Pragul de oprire trebuie să acopere distanța de frânare și marjele de întârziere și localizare. Validarea CMake privește reutilizarea nucleului și protocolul pe un harness local. TalOS își validează separat detecția geometrică la linie, comanda de oprire și observațiile pentru întregul șasiu.

[Raportul de execuție E3](EXECUTION_STATUS.md#e3--predare-pentru-review) · [Jurnalul defectelor](ERROR_LOG.md) · [Verdict arhitectural](EXECUTION_STATUS.md#verdict-final-e3) · [Manifest final](review-e3-2026-11-25/SHA256SUMS)
