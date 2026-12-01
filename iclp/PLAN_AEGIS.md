# AEGIS · Plan tehnic și decizia formală de la 20 noiembrie 2026

**GO formal.** Pe 15 noiembrie, TLC a reprodus defectul de expirare și a terminat verificarea modelului corectat pentru doi agenți și două zone. În starea 8 a urmei, ambii agenți se află în Z1. Rerularea a verificat 663 de stări distincte, inclusiv progresul condiționat. Implementările în cele două limbaje încep după ce Adrian confirmă aprobarea perechii de către Asist. Bogdan Macovei. [Contraexemplu](spec/counterexample_expiry.txt) · [Rerulare](spec/corrected_tlc.txt)

## Pasul 0 · Audit pe Mac

Probe executate pe MacBook Pro cu Apple M3 Pro, macOS 27.2.1, arm64. Programele de probă și cache-ul de descărcare au avut directoare temporare în `iclp/spec/`.

| Componentă | Rezultat observat pe 15 noiembrie |
|---|---|
| Java și TLA+ | OpenJDK 26 (build 26+35). Inițial lipseau un CLI TLC din PATH și un `tla2tools.jar` în locațiile verificate. JAR-ul oficial v1.7.4 descărcat local a rulat `pcal.trans` 1.11 și `tlc2.TLC` 2.19. |
| Clang / ThreadSanitizer | Apple Clang 21.0.0. `clang++ -std=c++20 -pthread -fsanitize=thread -O1 -g` a compilat și legat un program cu două `std::jthread`. Cu incrementarea sub mutex, programul a ieșit cu 0. După scoaterea mutexului, TSan a raportat `WARNING: ThreadSanitizer: data race`. |
| Rust / Cargo | `rustc` și `cargo` 1.96.0, țintă `aarch64-apple-darwin`. Un test compilat cu `rustc --test` a pornit și a așteptat un fir de execuție. |
| Loom | Crate-ul lipsea din cache-ul Cargo inspectat. Cargo a rezolvat și compilat Loom 0.7.3 într-o probă izolată. `cargo test` a trecut un `loom::model` cu două fire, `Arc<Mutex<_>>`, `mpsc::channel` și un contor incrementat explicit. |
| Go de rezervă | `go version` a raportat `go1.27.2 darwin/arm64`. Proba `-race` aparține etapei de fallback. |

Pentru a reface descărcarea TLA+ și ambele rulări din rădăcina TalOS, comenzile de mai jos folosesc exclusiv directoare de lucru sub `iclp/`. JAR-ul de audit a fost temporar. Suma SHA-1 este cea publicată de proiect. [Distribuția oficială v1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4)

```sh
cd iclp/spec
mkdir -p .tlc/tmp
curl -fL -o .tlc/tla2tools.jar https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
printf '%s\n' 'bee4a54f3ee3d4afc347c3240ec2d9e93b075104  .tlc/tla2tools.jar' | shasum -a 1 -c -
aegis_java() {
    java -XX:-UsePerfData -XX:+UseParallelGC -Xmx512m \
        -Djava.io.tmpdir="$PWD/.tlc/tmp" -cp .tlc/tla2tools.jar "$@"
}
# Traducerea este deja inclusă. După editarea PlusCal, regenereaz-o cu
# aegis_java pcal.trans -nocfg AEGIS.tla
aegis_java tlc2.TLC -workers 1 -fp 0 -seed 1 -metadir .tlc/bug -config ExpiryBug.cfg AEGIS.tla
# Codul 12 este rezultatul așteptat al controlului cu defect.
aegis_java tlc2.TLC -workers 1 -fp 0 -seed 1 -metadir .tlc/corect -config Correct.cfg AEGIS.tla
```

Loom este o dependență de test. După aprobarea limbajelor și crearea crate-ului, din `iclp/rust_shield/` comanda minimă este `cargo add --dev loom@=0.7.3`. Testele instrumentate vor rula cu `RUSTFLAGS="--cfg loom" cargo test --test loom`. În audit, sandbox-ul a cerut acces la GitHub și crates.io pentru descărcări și la un socket local RMI pentru TLC. [Ghidul Loom](https://docs.rs/loom/0.7.3/loom/)

## Sprintul formal · 15–20 noiembrie

| Probă | Criteriu de acceptare | Rezultat |
|---|---|---|
| Defect injectat | Exclusivitatea fizică singură trebuie să eșueze după intrarea lui B, cu A rămas în zonă. | TLC, cod 12. A intră în starea 4. În starea 6 tabela se eliberează. B primește generația 2 în starea 7 și intră în starea 8. |
| Corecție | Același algoritm, cu `ReleaseOnExpiry = FALSE`, toate invariantele, verificarea de blocaje și proprietățile temporale active. | TLC, cod 0. 1.617 stări generate, 663 distincte, 0 rămase, adâncime 13. |
| Control al ipotezei de ieșire | Într-o copie a modelului corectat, se scoate numai `WF_vars(Leave(a))`. | TLC, cod 13. B poate sta la nesfârșit în Z1 după expirare, cu A înaintea liniei. Progresul eșuează și zona rămâne protejată. |

Fiecare agent emite cel mult o cerere și alege independent Z1 sau Z2. Pot concura pe aceeași zonă sau traversa în paralel zone diferite. Fiecare zonă acordă generațiile 1 și 2 cel mult o dată fiecare. O cerere revocată se termină înaintea liniei. Cele două copii ale confirmării de ieșire se livrează în orice ordine, inclusiv după reatribuire. Un duplicat de la *același* agent după o nouă cerere a acelui agent va fi testat în implementări. [Specificație PlusCal și traducere TLA+](spec/AEGIS.tla)

`Occupants(z)` numără agenții aflați fizic în traversare pe traseul către z, folosind doar `pos` și `req`. `Cross` mută șasiul peste linie și comite `OCCUPIED` într-un singur pas. `Leave` marchează ieșirea spatelui șasiului și pune confirmarea în tranzit. Din acest motiv o zonă poate rămâne `OCCUPIED` cu zero ocupanți fizici. `Expire` este independent de deplasare. În `RESERVED`, invalidează tokenul înaintea liniei, apoi `Reclaim` eliberează zona. În `OCCUPIED`, configurația corectată setează doar bitul de expirare.

`TypeOK` verifică domeniile, `TableOK` consistența grantului, `PhysicalExclusion` cel mult un ocupant pe zonă, `OccupantAgreement` titularul și generația fiecărui ocupant, iar `ExitEvidence` justifică păstrarea zonei după ieșire. `Service` cere ca fiecare cerere deja depusă să primească grant. `Clearance` cere ca fiecare generație ocupată să fie eliberată. Ipotezele de echitate slabă din `FairSpec` cer executarea pașilor continuu activabili de servire, trecere sau renunțare, ieșire, recuperare a rezervării și livrare a confirmării. Traficul și numărul de mesaje sunt finite. Expirarea poate interveni oricând. Siguranța trebuie să țină și când șasiul se oprește sau livrarea întârzie oricât. [Configurația cu defect](spec/ExpiryBug.cfg) · [Configurația corectată](spec/Correct.cfg)

## Contractul C++20 · `aegis::ReservationManager`

Nucleul din `iclp/cpp_shield/` va conține numai C++20 și biblioteca standard, cu zero headere ROS 2 sau `rclcpp`. Clasele și testele folosesc identificatori de agent și zonă, o generație monotonă pe zonă, un timp logic întreg `Tick` și valori copiate. `Lease` cuprinde `(agent, zone, gen)`, astfel încât mesajul primit se poate compara integral cu grantul curent. Tabelul de mai jos este schița inițială. Contractul E0 acceptat pe 23 noiembrie este referința pentru implementare, precizează rezultatele, revizuiește semnătura de trecere și adaugă observația de intrare și rearmarea. [Contract E0 și matrice](CONTRACT_E0.md)

| Operație propusă | Precondiție și efect |
|---|---|
| `request(AgentId, ZoneId) → RequestResult` | Agent înaintea liniei, o singură cerere activă per agent. Înregistrează cererea. O repetare cât aceeași cerere este în așteptare este idempotentă. |
| `try_grant(AgentId, Tick ttl) → optional<Lease>` | Acordă numai cereri pendinte pe zone `FREE`, cu TTL pozitiv. Sub aceeași încuietoare incrementează generația, fixează termenul și trece în `RESERVED`. Dacă zona este ocupată, cererea rămâne în așteptare. La epuizarea generațiilor sau la depășirea intervalului de timp, refuză grantul. |
| `advance_to(Tick now)` | Avansează monoton ceasul injectat. La `now >= deadline`, invalidează tokenul rezervat pe partea sigură a liniei și permite recuperarea zonei după invalidare. Pe o zonă angajată păstrează faza, titularul și generația. Un tick repetat este idempotent. |
| `try_cross(Lease) → bool` | La linie verifică agentul, zona, generația, tokenul local, poziția și valabilitatea la tick-ul curent. Comite `OCCUPIED` înainte de autorizarea mișcării. Refuzul ține agentul oprit. |
| `observe_exit(Lease) → optional<ExitAck>` | Adaptorul a observat ieșirea întregului șasiu. Înregistrează `exited` pentru traversarea potrivită și emite confirmarea cu tripletul grantului. Tabela păstrează zona până la livrare. |
| `deliver(ExitAck) → bool` | Eliberează o singură dată, pentru `OCCUPIED` și tripletul curent, după ieșirea înregistrată. O copie veche, duplicată sau cu titular greșit lasă grantul curent intact. |
| `snapshot() const → Snapshot` | Returnează o copie coerentă a pozițiilor și tabelei. Testele numără șasiurile din poziții și confruntă rezultatul cu tabela. |

Apelurile care concurează au câte un punct de linearizare sub același `std::mutex`. Concurenții din harness vor fi `std::jthread`. Arbitrul actualizează timpul înaintea deciziei de traversare pentru tick-ul respectiv. La egalitate cu termenul, tokenul este expirat. Mesajele, comenzile hardware și callback-urile se livrează după eliberarea mutexului. Adaptorul folosește nucleul ca autoritate unică de trecere. O autorizare comisă conservă zona inclusiv dacă vehiculul se oprește imediat. Un grant observat anterior într-un snapshot nu constituie autorizare de mișcare.

În integrarea TalOS, aceleași fișiere sursă vor fi incluse 1:1 în `workspace/src/safety_shield`. Adaptorul ROS 2 va primi comanda politicii și poziția din scan matching, va aplica decizia de trecere sau oprire și va publica efectiv comanda post-shield. Linia din amonte folosește distanța de oprire măsurată la viteza maximă, plus marjele de întârziere și de localizare. Pentru trasee cu mai multe zone se cere următoarea zonă în ordine canonică Z1, Z2, după degajarea celei curente. Limita arhitecturală ulterioară este de patru zone. [Arhitectura TalOS, §3 și §4.6](../PROPUNERE_ARHITECTURA.md)

## Implementarea paralelă în Rust și probele comune

După aprobarea perechii, `iclp/rust_shield/` va implementa același protocol sincron în **cel mult 299 de linii Rust de producție**, conform convenției acceptate în review-ul E0 din 23 noiembrie. Se numără protocolul, dispecerul, sincronizarea și selecția primitivelor Loom după `cargo fmt`. Testele și harness-ul exclusiv de test au un total separat, iar raportul publică și totalul cumulat. Firul arbitrului și clienții folosesc `std::thread`, `std::sync::mpsc` pentru mesaje și `Arc<Mutex<T>>` pentru starea partajată. Arbitrul serializează tranzițiile sub mutex. Nu se folosesc Tokio, `async` sau `await`. Comanda explicită `AdvanceTo(t)` avansează timpul fără a depinde de ordinea în care se trezesc firele.

În build-ul Loom, aceleași funcții de tranziție sunt apelate prin primitivele instrumentate `loom::thread`, `loom::sync::mpsc`, `loom::sync::{Arc, Mutex}` selectate cu `cfg(loom)`. Fiecare scenariu mic se execută în `loom::model`; operațiile concurente se termină prin confirmări și `join`. Se consemnează limitele efective de explorare. `rustc` verifică tipurile și restricțiile `Send`/`Sync`. Oracolul de protocol citește pozițiile fizice. [Documentația autorilor Loom](https://docs.rs/loom/0.7.3/loom/)

| Scenariu comun | Rezultat cerut în C++20 și Rust |
|---|---|
| Replay-ul celor 8 stări TLC | Cu defectul injectat în test, oracolul găsește doi ocupanți. Cu regula corectată, B așteaptă până după ieșirea lui A și livrarea confirmării. |
| Expirare și intrare concurente | Dacă expirarea câștigă, A rămâne înaintea liniei. Dacă intrarea câștigă, expirarea păstrează zona ocupată. |
| Confirmare întârziată sau duplicată | Ieșirea fizică singură păstrează zona. O confirmare veche primită după un nou grant pentru același agent și aceeași zonă este ignorată prin generație. |
| Zone independente și titular imobilizat | A și B pot traversa simultan pe zone distincte. Pe aceeași zonă, un titular imobilizat blochează controlat intrarea următoare inclusiv după expirare. |

Pentru C++20, fiecare scenariu va rula cu aserțiuni și TSan activ. TSan detectează accesul concurent nesincronizat. Încălcarea de protocol într-un arbitru corect sincronizat este detectată de aserțiunea de exclusivitate. Pentru Rust se vor rula separat testele standard și cele Loom. **Fallback Go, maximum două ore de la blocajul Loom**, inclusiv diagnostic și replay. Se rezervă cel mult 30 de minute pentru a reduce proba la doi agenți, un tick și o zonă disputată. Dacă replay-ul încă nu rulează, timpul rămas se alocă alternativei C++20 + Go propuse lui Macovei. Proba Go folosește canale, mutex, același ceas și `go test -race ./...`. La expirarea bugetului se consemnează exact ce a trecut. [Deciziile ICLP](../DECIZII.md)

## Etape, roluri Codex și predare

| Fereastră | Model recomandat | Livrabil și condiție |
|---|---|---|
| 15–20 nov. 2026 | `gpt-6-astra` | Arhitectură, PlusCal/TLA+, review al ipotezelor de concurență, urmă de defect și rerulare. Dacă lipsea urma sau rerularea curată la termen, verdictul era No-Go pentru integrare și AEGIS continua ca proiect ICLP autonom. |
| 21 nov. – 5 dec. | `gpt-6.1-sol` pentru AEGIS după aprobare | Conform actualizării `DECIZII.md` din 21 nov., AEGIS poate continua în paralel cu C1, din capacitate separată de orele C1. Dovezile formale din 15 nov. sunt disponibile. |
| După aprobarea perechii, în timpul alocat ICLP până la finalul semestrului 1 | `gpt-6.1-sol` | Implementările C++20 și Rust, testele unitare, replay-ul comun și probele TSan/Loom. Se rezervă cele două ore de replay prevăzute în follow-up. |
| Review și referat ICLP | `gpt-6-astra` pentru concurență și corespondența cu modelul, `gpt-6.1-sol` pentru corecții și rerulări | Se compară predicția IA, contraexemplul, aserțiunea sau diagnosticul efectiv și rezultatul după remediere. Se păstrează și cazurile în care un instrument nu detectează defectul. [Jurnalul cerințelor 5 și 6](referat/ERROR_LOG.md) |
| Mai 2027, E5 | `gpt-6-astra` pentru review-ul contractului AEGIS | Predare către echipa TalOS pentru ablația cu/fără shield pe aceeași politică. Se măsoară coliziunile, intrările cu grant expirat, opririle după pierderea confirmării, blocajele și timpul total de traversare. |

Calendarul și condiția de Go provin din [arhitectură, §6](../PROPUNERE_ARHITECTURA.md) și din [verificarea Red Team, §4](../RED_TEAM_FOLLOWUP.md).

## Organizarea execuției · actualizare din 22 noiembrie 2026

Se recomandă două conversații persistente în același workspace. Arhitectul deține contractul, criteriile de acceptare și review-ul. Software Engineer implementează, testează și remediază autonom faza curentă. Adrian transmite acceptarea fazei și confirmarea aprobării limbajelor. Sursele de predare sunt fișierele din `iclp/`. La finalul fiecărei faze, executantul se oprește pentru review conform fluxului cerut de Adrian.

Modelele recomandate păstrează guvernanța Q1 din `DECIZII.md`. `gpt-6-astra` conduce contractele, specificația formală și review-ul concurenței. `gpt-6.1-sol` implementează C++20/Rust, automatizează verificările și remediază observațiile. Recomandările se referă la împărțirea muncii în AEGIS. Arhitectul verifică direct sursele și dovezile produse în workspace.

### Fazele și acceptarea lor

| Fază | Responsabil și model recomandat | Rezultat necesar pentru acceptare |
|---|---|---|
| E0 · Contract executabil | Arhitect, `gpt-6-astra`, cu analiza executantului | Contract complet pentru ciclul agentului, timp, erori și repetarea apelurilor. Matrice acțiune PlusCal → operație API → test. Delimitare explicită între modelul finit și extensiile implementării. Comenzi reproductibile pentru cele două configurații TLC. |
| E1 · C++20 complet | Software Engineer, `gpt-6.1-sol`; review `gpt-6-astra` | `ReservationManager` compilabil independent, teste secvențiale și concurente, replay-ul defectului și al corecției, TSan executat. Testele apelează API-ul public. Fiecare caz de acceptare are comandă, rezultat și dovadă. |
| E2 · Rust sincron complet | Software Engineer, `gpt-6.1-sol`; review `gpt-6-astra` | Același contract și aceleași scenarii, compilare și teste standard, Loom pe aceeași logică de tranziție cu primitive instrumentate și ceas logic explicit. Se raportează limitele explorării și numărul de linii conform convenției fixate în E0. Fallback-ul Go păstrează bugetul de două ore. |
| E3 · Predare ICLP | Software Engineer, `gpt-6.1-sol`; acceptare `gpt-6-astra` | Reproducerea verificărilor dintr-un director de build curat în `iclp/`, comparația rezultatelor C++/Rust, jurnal complet al defectelor observate și referat aliniat enunțului efectiv. Predarea nucleului C++ include instrucțiunile de reutilizare și limitele contractului. |

E1 este acceptată înainte de pornirea E2, pentru ca Rust să primească un contract stabil. În interiorul fiecărei faze, executantul alege implementarea și rezolvă problemele locale până la îndeplinirea criteriilor. O modificare a semanticii grantului, a modelului fizic sau a ipotezelor de progres se întoarce la arhitect cu o propunere concretă și impactul asupra probelor. O reparație locală de compilare sau de test se face în faza curentă.

### Punctele analizate în E0

Lista de mai jos consemnează întrebările inițiale. Soluțiile sunt acceptate în secțiunea de verdict și în contractul E0.

1. **Reutilizarea agentului.** Modelul actual permite o singură cerere per agent. API-ul trebuie să definească revenirea din `exited` în `before_line`, momentul în care se poate schimba zona cerută și repetarea cererii după revocare. O nouă cerere trebuie să păstreze generațiile istorice distincte. Scenariul cu o confirmare veche pentru același agent și aceeași zonă, după un grant nou, primește un test explicit. Acoperirea formală a acestui scenariu se declară separat de rezultatul celor 663 de stări.
2. **Timp și rezultate observabile.** Se fixează comportamentul la timp descrescător, egalitate cu deadline-ul, TTL zero, overflow, identificatori invalizi, token vechi și repetarea fiecărei operații. Operațiile refuzate au postcondiții explicite. Ceasul logic trebuie actualizat în ordinea convenită înaintea autorizării intrării.
3. **Modelul fizic și autorizarea.** În PlusCal, trecerea fizică și `OCCUPIED` sunt atomice. Implementarea comite rezervarea ocupată înaintea comenzii de mișcare. Contractul trebuie să descrie această rezervare conservatoare și raportarea poziției fizice. Harness-ul urmărește șasiurile independent de tabela arbitrului, astfel încât defectul injectat să păstreze dovada prezenței lui A. Pentru viitorul adaptor, confirmarea ieșirii trebuie legată de traversarea curentă și de degajarea întregului șasiu.
4. **Progres.** În modelul finit, `Service` și `Clearance` depind de echitate, ieșire și livrare. Se definește cine deservește cererile în program. Testele verifică progresul în scenariile finite asumate și blocarea controlată a zonei când ieșirea sau confirmarea lipsește.
5. **Limita Rust.** Formularea anterioară a acestui plan a inclus testele și harness-ul în cele 299 de linii. Această convenție este o alegere introdusă în plan și trebuie evaluată în E0 față de cerința de implementare sincronă sub 300 de linii. Se fixează explicit fișierele numărate și se păstrează lizibilitatea. Orice propunere de schimbare a convenției se prezintă arhitectului înainte de E2.
6. **Materialul de evaluare.** Pentru referatul final se verifică enunțul complet ICLP, inclusiv cerințele 5 și 6. Fișierele curente conțin rezumate ale cerințelor. Executantul înregistrează pentru fiecare experiment modelul IA folosit efectiv, predicția făcută înaintea probei, diagnosticul instrumentului și rezultatul după corecție.

### Predare E0 din 22 noiembrie · verdict din 23 noiembrie

**Statut: ACCEPTAT arhitectural.** Cele șase soluții din tabel sunt acceptate, cu precizările integrate în T03 și T12. Alegerea lui Adrian este C++20 + Rust sincron. În deciziile consultate sunt consemnate alegerea perechii și trimiterea mesajului către Macovei. Confirmarea răspunsului cadrului didactic îi aparține lui Adrian. GO-ul din 15 noiembrie privește modelul finit. Pornirea E1 depinde de confirmarea aprobării perechii, conform instrucțiunii inițiale a lui Adrian. [Contract și matrice T01–T12](CONTRACT_E0.md) · [Verdict și rerulare independentă](referat/EXECUTION_STATUS.md#verdict-arhitectural-din-23-noiembrie-2026)

| Punct E0 | Decizie acceptată |
|---|---|
| Reutilizare | După revocare înaintea liniei se poate cere imediat o zonă. După ieșire, livrarea confirmării și apoi `rearm(Lease)` cu observație nouă fac agentul disponibil. Generațiile cresc pe zonă și la reîntoarcerea aceluiași agent. |
| Timp și erori | Tick și generație pe 64 de biți, adunare verificată, fără revenire la zero. `advance_to` procesează toate termenele scadente. `try_cross(Lease,t)` verifică sub mutex că t este tick-ul curent și precedă deadline-ul. Contractul fixează rezultatul fiecărei repetări și starea după refuz. |
| Poziție și autorizare | `try_cross` comite OCCUPIED înaintea comenzii. `observe_entry(Lease)` și `observe_exit(Lease)` înregistrează observații asociate aceleiași traversări. Harness-ul numără șasiuri independent de tabelă. |
| Progres | Un dispecer sincron deservește în rotație cererile pendinte. Probele finite acoperă servirea și degajarea cu ieșire și livrare, precum și blocarea controlată în absența lor. |
| Cele 299 de linii Rust | Plafonul se aplică pentru **toată implementarea livrată** din `rust_shield/src/**/*.rs`, inclusiv protocolul, firul arbitrului, canalele și selecția primitivelor Loom. Testele și harness-ul exclusiv de test se plasează în `rust_shield/tests/**/*.rs` și se raportează separat și cumulat. Fișierele au newline final. Se numără toate liniile fizice, inclusiv comentariile și liniile goale, după `cargo fmt`. Configurația Cargo și dependențele terțe stau în afara ambelor totaluri. Orice logică proprie de producție în alt director se adaugă la plafon. Această decizie înlocuiește convenția inclusivă introdusă de arhitect în planul inițial și păstrează lizibile oracolul independent și testele de intercalare. |
| Evaluare ICLP | Enunțul integral a fost confruntat cu transcrierea locală. Pentru fiecare experiment se păstrează modelul IA efectiv identificabil, predicția anterioară probei, comanda, diagnosticul, corecția și rezultatul, inclusiv limitele instrumentului. În referat se citează „defect și corecție”, cu ambele numerotări (PDF p. 2, punctul 7 / transcriere, punctul 6). |

Din rădăcina TalOS, `sh iclp/spec/reproduce-e0.sh` verifică distribuția TLC, rulează ambele configurații și compară urma cu referința. Fiecare invocare scrie loguri într-un director nou sub `iclp/referat/`. Matricea T01–T12 este specificația de test acceptată pentru E1/E2. Review-ul a reprodus ambele rezultate și a verificat identitatea dintre traducerea PlusCal regenerată și TLA+ livrat.

### Dovezi și review

La E0, executantul creează `iclp/referat/EXECUTION_STATUS.md` și îl actualizează la fiecare predare. Pentru fiecare fază, raportul conține scopul, lista fișierelor schimbate, criteriile îndeplinite, comenzile exacte cu directorul de rulare, versiunile instrumentelor, codurile de ieșire și căile către loguri. Se consemnează testele omise sau limitate, abaterile de contract și întrebările rămase. Sursele verificate se identifică prin commit, dacă există un repository utilizabil pentru `iclp/`, sau printr-un manifest SHA-256. Dovezile sunt produse după ultima modificare relevantă.

Arhitectul citește raportul și modificările, verifică punctele de linearizare și corespondența cu specificația, apoi reproduce probele relevante. Verdictul este `ACCEPTAT` sau `DE REMEDIAT`, cu observații concrete și criterii de închidere. Adrian poate declanșa review-ul prin mesajul „E1 este gata pentru review, vezi iclp/referat/EXECUTION_STATUS.md”. Acceptarea se consemnează în același raport înaintea lansării fazei următoare.

Pentru defectul de expirare, aserțiunea de exclusivitate trebuie să eșueze în varianta injectată chiar când toate accesările sunt serializate corect. Rularea TSan raportează separat cursele de date observate. Testele Loom folosesc logica reală a implementării. Compararea celor două limbaje verifică aceleași evenimente și rezultate observabile, inclusiv generația, poziția, faza și deciziile de autorizare.

### Pornirea conversației Software Engineer

Prompt recomandat pentru prima sarcină, E0, înaintea implementărilor.

```text
Ești Software Engineer pentru AEGIS în /Users/adriandiaconescu/Desktop/TalOS.
Lucrezi împreună cu un arhitect care va verifica fiecare fază.

Citește DECIZII.md, iclp/README.md, iclp/PLAN_AEGIS.md,
iclp/spec/AEGIS.tla, configurațiile și logurile TLC,
iclp/referat/ERROR_LOG.md și RED_TEAM_FOLLOWUP.md §4.
Toate scrierile, inclusiv build-uri, cache-uri și loguri, sunt în iclp/.

Execută E0 din PLAN_AEGIS.md. Pregătește contractul complet și matricea
PlusCal–API–teste, cu soluții concrete pentru punctele deschise din E0.
Actualizează planul cu propunerile identificate explicit ca fiind în review.
Verifică reproducerea configurațiilor TLC și păstrează logurile noii rulări.
Creează iclp/referat/EXECUTION_STATUS.md cu dovezile și propunerile tale.

Starea aprobării C++20 + Rust este cea confirmată explicit de Adrian.
Faza curentă este pregătirea contractului. Implementările sunt fazele E1/E2.
Rezolvă autonom problemele locale ale fazei și prezintă rezultatul complet
pentru review. Încheie la predarea E0 și așteaptă verdictul arhitectului.
```
