# AEGIS · Predare pentru review arhitectural

**E0 · ACCEPTAT arhitectural · 23 noiembrie 2026.** Contractul comun și cele 12 scenarii sunt acceptate cu precizările de ceas și linearizare integrate în T03 și T12. Arhitectul a verificat manifestul predat, a reprodus ambele rezultate TLC și a regenerat traducerea PlusCal. E1 este pregătită tehnic pentru lansare după confirmarea aprobării limbajelor de către Adrian. [Contract și matrice](../CONTRACT_E0.md) · [Decizii în plan](../PLAN_AEGIS.md#predare-e0-din-22-noiembrie--verdict-din-23-noiembrie) · [Verdict detaliat](#verdict-arhitectural-din-23-noiembrie-2026)

**Limbaje.** Adrian a ales C++20 + Rust sincron. Documentele consemnează mesajul trimis către Macovei și condiția ca Adrian să confirme aprobarea perechii. Mesajul de predare E0 nu comunică un răspuns nou al cadrului didactic. Raportul păstrează această distincție. [Decizii](../../DECIZII.md)

## Rezultate observate

| Probă din 22 noiembrie | Predicție consemnată înainte de rulare | Diagnostic, cod și comparație |
|---|---|---|
| ExpiryBug.cfg · SafetySpec, ReleaseOnExpiry=TRUE, PhysicalExclusion | A rămâne în Z1 până la a doua intrare, cod 12. | Cod **12**, `Invariant PhysicalExclusion is violated.` Toate variabilele din cele opt stări coincid cu urma din 15 nov. La starea 6 tabela e liberă deși A este în Z1. La 8 A și B sunt în Z1, cu B titular pe generația 2. 372 generate, 198 distincte, 69 în coadă la oprire. [Log integral](e0-2026-11-22/tlc/ExpiryBug.log) · [Referință](../spec/counterexample_expiry.txt) |
| Correct.cfg · FairSpec, ReleaseOnExpiry=FALSE | Configurația corectată termină cu 663 de stări distincte și cod 0. | Cod **0**, 1.617 generate, **663 distincte**, 0 în coadă, adâncime **13**, șase ramuri temporale. Au trecut TypeOK, TableOK, PhysicalExclusion, OccupantAgreement și ExitEvidence, controlul implicit de blocaj și proprietățile Service și Clearance sub echitatea din FairSpec. [Log integral](e0-2026-11-22/tlc/Correct.log) · [Referință](../spec/corrected_tlc.txt) |

Corecția testată este ramura existentă care menține titularul și generația în OCCUPIED la expirare. Cele două configurații folosesc același modul. Comparatorul a verificat urma de la starea 1 până la statistica de oprire și criteriile numerice ale configurației corectate. Scriptul a returnat **0**. [Coduri TLC capturate](e0-2026-11-22/tlc/exit-codes.txt) · [Experimentul istoric 001](ERROR_LOG.md)

**Instrumente.** OpenJDK 26, build 26+35-2893. Distribuție TLA+ v1.7.4, SHA-1 verificat `bee4a54f3ee3d4afc347c3240ec2d9e93b075104`. TLC2 2.19, revizia 5a47802. Căutare în lățime, un worker, fp 0, seed 1, heap maxim 512 MiB. Traducerea TLA+ inclusă în modul a fost intrarea ambelor verificări. [Versiune Java](e0-2026-11-22/tlc/java.log) · [Scriptul exact](../spec/reproduce-e0.sh)

**Incident local rezolvat.** Descărcarea inițială prin curl a dat codul 6 la rezolvarea github.com. Descărcarea permisă a reușit, cod 0. Prima invocare a scriptului în sandbox a terminat cu 1 după două coduri TLC 255. JVM a primit `Operation not permitted` la deschiderea socketului RMI, înainte de explorare. Aceeași comandă cu permisiunea de socket a produs rezultatele din tabel. [Log defect, tentativă inițială](e0-2026-11-22/rmi-refuzat/ExpiryBug.log) · [Log corect, tentativă inițială](e0-2026-11-22/rmi-refuzat/Correct.log) · [Coduri inițiale](e0-2026-11-22/rmi-refuzat/exit-codes.txt)

## Reproducere și identificarea fișierelor

Comenzile de verificare pornesc din rădăcina TalOS.

```sh
cd /Users/adriandiaconescu/Desktop/TalOS
shasum -a 256 -c iclp/referat/review-e0-2026-11-23/SHA256SUMS
sh iclp/spec/reproduce-e0.sh
```

Scriptul creează un director nou pentru loguri la fiecare rulare și îl afișează. JAR-ul, tmp-ul Java, directorul de lucru al JVM, home-ul logic și metadatele TLC sunt în `iclp/spec/.tlc/`. La prima utilizare este necesar acces la distribuția oficială, apoi este suficient JAR-ul verificat. Pe acest host TLC cere dreptul de a deschide socketul RMI. Directoarele celor două invocări E0 au fost grupate în `e0-2026-11-22/`.

| Fișiere schimbate sau create | Rol în predare |
|---|---|
| [PLAN_AEGIS.md](../PLAN_AEGIS.md) | Propunerile pentru cele șase puncte și statutul lor. |
| [CONTRACT_E0.md](../CONTRACT_E0.md) | Stări, identitate, interfață comună, pre/postcondiții, ceas, linearizare, mediu fizic, ipoteze de progres și matricea T01–T12. |
| [reproduce-e0.sh](../spec/reproduce-e0.sh) | Comenzi TLC pentru ambele configurații, câte un log cu stdout și stderr pentru fiecare probă și verificări automate. |
| [EXECUTION_STATUS.md](EXECUTION_STATUS.md) și [SHA256SUMS](e0-2026-11-22/SHA256SUMS) | Raport de predare și identificarea exactă a intrărilor și dovezilor. |
| [tlc/](e0-2026-11-22/tlc/) și [rmi-refuzat/](e0-2026-11-22/rmi-refuzat/) | Fiecare conține `ExpiryBug.log`, `Correct.log`, `exit-codes.txt` și `java.log`. |

Git-ul TalOS este la `ee26c3f420ce2c111c04daa4669eb6ef93089f53` la predare și exclude `/iclp/`. Manifestul SHA-256 identifică spec-ul, configurațiile, referințele din noiembrie, documentele de decizie, predarea și logurile. JAR-ul descărcabil este identificat separat și verificat de script. Manifestul identifică versiunea de predare, anterioară adăugării verdictului.

Manifestul din 22 noiembrie a trecut integral înainte de editările arhitectului. Versiunile pre-review ale celor trei documente modificate sunt păstrate în `review-e0-2026-11-23/submitted/`. Manifestul din 23 noiembrie identifică documentele acceptate și dovezile review-ului. Compararea directă a manifestului vechi cu documentele curente va semnala cele trei revizuiri documentare. [Verificare înainte de review](review-e0-2026-11-23/manifest-before.txt) · [Manifest curent](review-e0-2026-11-23/SHA256SUMS)

## Propuneri la predarea din 22 noiembrie

Tabelul consemnează propunerile executantului. Verdictul din 23 noiembrie le acceptă pe toate șase, cu precizările documentate mai jos.

| Subiect | Propunere de acceptat sau amendat | Verificare planificată |
|---|---|---|
| Reutilizare | Permite cerere nouă după revocare sau după livrare și rearmare fizică. Menține generația pe zonă și identifică rearmarea prin ultimul lease. | T03, T09, inclusiv duplicatul vechi în timp ce așteaptă confirmarea unei traversări noi a aceluiași agent. |
| Timp și erori | Acceptă tick explicit la trecere, refuzuri fără mutație, termen exclusiv și aritmetică verificată. | T02–T04, T10–T12. |
| Ocupare fizică | Acceptă intervalul dintre autorizare și observarea intrării. Intrarea și ieșirea sunt observații legate de lease. Aserțiunea citește traseele și pozițiile șasiurilor din harness. | T05–T07, T11. |
| Progres | Deservire în rotație, sarcini finite, generații disponibile, ieșire și livrare eventuale. Titularul sau confirmarea lipsă mențin zona protejată. | T07–T08. |
| Rust | Plafon propus de 299 de linii pentru producție, incluzând dispecerul și sincronizarea. Două totaluri suplimentare vor arăta efortul de test și dimensiunea cumulată. Planul precizează fișierele și convenția istorică inclusivă. | E2, după verdict. Numără liniile fizice cu `find src -type f -name '*.rs' -exec cat {} + | wc -l` și analog pentru `tests`, din `iclp/rust_shield/`. |
| Referat | Jurnal pentru modelare, interacțiunea cu IA, implementare și testare, cu o concluzie per etapă la prezentare. Exemplul 001 este ancora pentru defectul detectat și corecția verificată. | Acoperirea enunțului de mai jos, completată la fiecare fază. |

## Enunț și trasabilitatea evaluării

Am verificat cele două pagini din enunțul Ioanei Leuștean și al lui Bogdan Macovei și transcrierea locală. La pagina 2, după (5), PDF-ul tipărește **(7)** pentru exemplul de eroare și corecție. În aceeași pagină, variantele A și B trimit la pașii (1)–(6). Transcrierea numerotează acel exemplu **6**. În referat se păstrează titlul cerinței și ambele repere. [Enunț PDF](/Users/adriandiaconescu/Downloads/proiect-suplimentar.pdf) · [Transcriere locală](/Users/adriandiaconescu/Desktop/ICLP/proiect-suplimentar.md)

| Cerință | Dovadă disponibilă și faza următoare |
|---|---|
| (1) Modelare și verificare PlusCal/TLA+ | Modul, configurații, contraexemplu și rulare corectată, verificate în E0. |
| (2), (3) Generare cu IA din specificație, implementări complete și probe proprii fiecărui limbaj | Contract și matrice pregătite. Codul și rezultatele C++/TSan aparțin E1, Rust standard/Loom aparțin E2. |
| (4) Două limbaje | Enunțul tipărit enumeră Java, Haskell, Go și Erlang. AEGIS urmează varianta B și precizarea locală din 14 noiembrie privind alegerea limbajelor pentru propuneri proprii. Starea alegerii și aprobării este cea consemnată la începutul raportului. |
| (5) Procesele și concluziile | Pentru fiecare experiment se înregistrează intrarea/promptul, modelul efectiv, predicția înainte de probă, instrumentul/comanda, diagnosticul și codul, remedierea, rezultatul verificat și concluzia. În E0, Codex (GPT-6 conform identificării din sesiune, fără un identificator mai fin expus) a primit modelul și cererea de reproducere. Predicțiile din tabel au precedat lansarea TLC. Concluzia este că regula de expirare schimbă exclusivitatea fizică în modelul finit. |
| Defect și corecție, (7) în PDF / 6 în transcriere | Expirarea pe OCCUPIED rupe exclusivitatea. Păstrarea zonei până la confirmarea ieșirii trece verificările. Comparația între predicție și diagnostic este consemnată în tabel și în jurnalul 001. E1/E2 adaugă comportamentul aserțiunilor și al instrumentelor folosite efectiv, inclusiv cazurile când un instrument nu semnalează defectul. |

## Limite și verdict

Cele 663 de stări corespund modelului cu o singură cerere per agent. Testele pentru reutilizare, deadline numeric, dispecer și decalajul autorizare–mișcare sunt specificate pentru E1/E2. Controlul istoric cu ipoteza de ieșire eliminată, descris în plan, nu face parte din cele două configurații livrate și nu a fost rerulat în E0. Verificarea formală privește traducerea TLA+ existentă. E0 nu a produs cod C++ sau Rust, măsurători de linii Rust ori rezultate TSan/Loom.

## Verdict arhitectural din 23 noiembrie 2026

**ACCEPTAT.** Contractul permite implementarea E1 pe criteriile T01–T12. Review-ul acceptă rearmarea după confirmare, separarea autorizării de observația intrării, semantica timpului și erorilor, progresul condiționat cu servire în rotație, convenția Rust și trasabilitatea referatului. Nu au rămas remedieri E0 pentru executant. Confirmarea aprobării limbajelor este condiția de lansare transmisă inițial de Adrian.

### Verificarea independentă

| Probă a arhitectului | Rezultat |
|---|---|
| Manifestul predării din 22 nov. | Toate intrările au trecut înainte de modificări. Copiile documentelor inițiale sunt arhivate. [Ieșire verificare](review-e0-2026-11-23/manifest-before.txt) |
| `sh iclp/spec/reproduce-e0.sh` | Scriptul a terminat cu 0. TLC defect a returnat 12, toate cele opt stări coincid cu referința. TLC corect a returnat 0, cu 1.617 stări generate, 663 distincte, coada goală, adâncime 13 și șase ramuri temporale. [Defect](review-e0-2026-11-23/tlc/ExpiryBug.log) · [Corect](review-e0-2026-11-23/tlc/Correct.log) · [Coduri](review-e0-2026-11-23/tlc/exit-codes.txt) |
| Regenerarea PlusCal într-o copie locală | `pcal.trans -nocfg AEGIS.tla` a returnat 0, iar `cmp` cu modulul livrat a returnat 0. Traducerea este identică octet cu octet. [Log](review-e0-2026-11-23/translation/translation.log) |

Prima rerulare a fost blocată de socketul RMI în sandbox, cu două coduri 255. Rerularea permisă a dat rezultatele de mai sus. Comenzile au folosit JAR-ul verificat și directoare de lucru exclusiv în `iclp/`. [Tentativa blocată](review-e0-2026-11-23/rmi-refuzat/exit-codes.txt)

Pentru reproducerea controlului traducerii, din `iclp/referat/review-e0-2026-11-23/translation/` s-au executat comenzile de mai jos pe copia modulului.

```sh
java -XX:-UsePerfData -Djava.io.tmpdir="$PWD/tmp" -Duser.home="$PWD/tmp" \
    -cp ../../../spec/.tlc/tla2tools.jar pcal.trans -nocfg AEGIS.tla
cmp AEGIS.tla ../../../spec/AEGIS.tla
```

### Precizări integrate în contract și plan

- T03 cere explicit `advance_to(t)` înainte de `try_cross(L,t)` în fiecare dintre cele trei instanțe. Aceasta elimină ambiguitatea dintre verificarea deadline-ului și refuzul unui tick viitor.
- T12 cere o ordine de linearizare compatibilă cu invocările și răspunsurile. Un snapshot poate include efectul unui apel concurent care a comis tranziția și încă nu a returnat. Verificarea numai prin ordinea răspunsurilor ar respinge execuții valide.
- Plafonul Rust de 299 de linii se aplică întregii implementări de producție, inclusiv dispecerului și instrumentării condiționale. Testele se raportează separat și cumulat, după formatare. Această decizie corectează restricția suplimentară introdusă de arhitect în planul inițial și păstrează testele lizibile.

Acceptarea privește contractul și probele modelului finit. Reutilizarea, timpul numeric și intervalul autorizare–mișcare vor fi verificate în E1/E2. Corespondența descrisă în contract este o decizie de proiectare. O demonstrație formală de rafinare a întregii implementări nu a fost executată. Acceptarea E1 va cere rezultatele reale T01–T12 și verificarea concurenței.

### Instrucțiuni pentru E1

**Model recomandat pentru executant — `gpt-6.1-sol`.** Se continuă în aceeași conversație Software Engineer după ce Adrian confirmă aprobarea perechii. Promptul următor este sarcina E1, utilizabil după această confirmare.

```text
E0 este ACCEPTAT în review-ul arhitectural din 23 noiembrie 2026.
Execută integral E1 din iclp/PLAN_AEGIS.md, folosind contractul acceptat
iclp/CONTRACT_E0.md și verdictul din iclp/referat/EXECUTION_STATUS.md.

Implementează aegis::ReservationManager în iclp/cpp_shield/, C++20 pur,
cu biblioteca standard, mutex și harness concurent bazat pe std::jthread.
Aplică semantica API și scenariile T01–T12, inclusiv precizările T03/T12.
Păstrează starea fizică a harness-ului independentă de tabela arbitrului.
Defectul de expirare trebuie să poată fi injectat exclusiv în build-ul de test.

Rulează testele secvențiale și concurente și configurația ThreadSanitizer.
În controlul defect, dovedește că oracolul detectează doi ocupanți.
În varianta corectată, verifică toate rezultatele contractuale și refuzurile.
Consemnează diagnosticul TSan separat de rezultatul aserțiunilor de protocol.
Pregătește comenzi reproductibile de build și test, cu eșecurile propagate.

Toate scrierile, cache-urile, build-urile și logurile sunt în iclp/.
Înregistrează predicțiile înaintea probelor și rezultatele efective în
referat/ERROR_LOG.md. Actualizează referat/EXECUTION_STATUS.md cu lista
fișierelor, comenzile, codurile, logurile, acoperirea T01–T12, limitele
și un manifest SHA-256 pentru sursele și dovezile finale E1.

Rezolvă autonom problemele locale de implementare și testare ale E1.
Pentru schimbări de contract, prezintă propunerea și impactul arhitectului.
Încheie la predarea E1 pentru review și așteaptă verdictul înainte de E2.
```

## E1 · Predare pentru review din 23 noiembrie 2026

**ÎN REVIEW.** Ordinul de execuție al lui Adrian a lansat E1 pe contractul E0 acceptat. Am implementat nucleul standard C++20, dispecerul sincron și harness-ul. Rezultatele confirmă comportamentul contractului pentru toate scenariile T01–T12. Propunerea pentru verdict folosește contractul E0 în forma acceptată. [Contract](../CONTRACT_E0.md) · [Plan](../PLAN_AEGIS.md) · [Predicții și rezultate](ERROR_LOG.md#002--e1--predicții-înaintea-probelor-din-23-noiembrie-2026)

| Fișier sau director | Conținutul predării |
|---|---|
| [reservation_manager.hpp](../cpp_shield/reservation_manager.hpp), [reservation_manager.cpp](../cpp_shield/reservation_manager.cpp) | API cu valori copiate, stare serializată printr-un singur mutex și dispecer cu proprietar unic. Testul mutației folosește o interfață condiționată la compilare. |
| [test_support.hpp](../cpp_shield/tests/test_support.hpp) | Aserțiuni cu locație, comparația refuzurilor cu snapshotul anterior și pozițiile/traseele fizice păstrate în harness. |
| [contract_tests.cpp](../cpp_shield/tests/contract_tests.cpp) | Scenarii secvențiale, replay defect/corectat și dispecer. |
| [concurrency_tests.cpp](../cpp_shield/tests/concurrency_tests.cpp) | Probe cu `std::jthread`, bariere și latches. T12 înregistrează invocările, răspunsurile, stările observate și ordinea martor. |
| [reproduce-e1.sh](../cpp_shield/reproduce-e1.sh) | Build-uri curate și probe standard/TSan. Verifică izolarea injecției și propagă eșecurile neașteptate. |
| [ERROR_LOG.md](ERROR_LOG.md), acest raport și [SHA256SUMS](e1-2026-11-23/SHA256SUMS) | Predicții, rezultate și identificarea surselor și dovezilor finale înainte de verdict. |
| [standard](e1-2026-11-23/standard/), [tsan](e1-2026-11-23/tsan/) | Versiunea compilatorului, comenzile exacte cu argumente, ieșirea probelor și codurile. Rulările preliminare sunt în subdirectoarele `preliminar-standard` și `preliminar-tsan`. |

### Reproducere E1

Comenzile pornesc din rădăcina TalOS.

```sh
cd /Users/adriandiaconescu/Desktop/TalOS
shasum -a 256 -c iclp/referat/e1-2026-11-23/SHA256SUMS
sh iclp/cpp_shield/reproduce-e1.sh standard
sh iclp/cpp_shield/reproduce-e1.sh tsan
```

Am folosit Apple Clang 21.0.0 (`clang-2100.4.1.1`), țintă `arm64-apple-darwin27.2.0`, cu `-std=c++20 -pthread -Wall -Wextra -Wpedantic -Werror -O1 -g`. Modul TSan adaugă `-fsanitize=thread` la compilare și linkare și setează `TSAN_OPTIONS=halt_on_error=1:exitcode=66:log_path=stderr`. Scriptul poate primi compilatorul prin `CXX`. Fiecare invocare pornește compilarea dintr-un nou director sub `iclp/cpp_shield/.build/`, care găzduiește și TMPDIR și cache-ul de module Clang. Logurile se scriu sub `iclp/referat/`. Intrările de log păstrează căile originale ale rundelor, iar directoarele au fost grupate ulterior sub `e1-2026-11-23/`. [Compilator](e1-2026-11-23/standard/compiler.log) · [Compilarea obiectului independent](e1-2026-11-23/standard/production-object.log) · [Build instrumentat](e1-2026-11-23/tsan/production-tests.log)

| Pas din fiecare configurație | Standard | TSan |
|---|---:|---:|
| Versiune compilator, obiect producție, executabil suită, executabil injecție | 0 fiecare | 0 fiecare |
| Compilarea API-ului de injecție cu macro-ul dedicat | 0 | 0 |
| Compilarea aceluiași API cu headerul de producție | 1 așteptat | 1 așteptat |
| Suita cu regula corectată | 0 | 0 |
| T06 cu defect injectat și aserțiune fizică activă | 12 așteptat | 12 așteptat |
| Scriptul după verificarea codurilor și a mesajelor | **0** | **0** |

[Coduri standard](e1-2026-11-23/standard/exit-codes.txt) · [Coduri TSan](e1-2026-11-23/tsan/exit-codes.txt)

**Rezultatul protocolului.** Ambele suite de producție au trecut cele 11 scenarii corectate. Ambele controale de mutație au eșuat exact la a doua intrare în Z1, cu `occupants=A,B count=2`. Injecția necesită compilarea întregii unități cu `AEGIS_TEST_EXPIRY_FAULT` și selectarea constructorului de test. Compilatorul confirmă că interfața lipsește din build-ul de producție. [Suită standard](e1-2026-11-23/standard/contract.log) · [Control standard](e1-2026-11-23/standard/expiry-control.log)

**Rezultatul ThreadSanitizer.** Zero diagnostice în execuțiile instrumentate ale suitei și controlului. Codul 12 este emis de harness după eșecul aserțiunii de protocol. [Suită instrumentată](e1-2026-11-23/tsan/contract.log) · [Control instrumentat](e1-2026-11-23/tsan/expiry-control.log) · [Rezumat TSan](e1-2026-11-23/tsan/tsan-result.txt)

### Acoperire T01–T12

Toate rândurile sunt executate de ambele comenzi de reproducere. `contract.log` conține rezultatele individuale pentru cele 11 scenarii de producție, iar `expiry-control.log` conține T06.

| Caz | Observații verificate |
|---|---|
| T01 | Inițializare și copie independentă, mulțimi vide, duplicate și limită zero refuzate. Invariante de tip, tabelă și agent verificate după fiecare pas din replay-ul corectat. |
| T02 | Cerere identică idempotentă, schimbare prematură refuzată, un singur grant, pendință păstrată, apoi generația 2 după confirmare. |
| T03 | Trei instanțe cu `advance_to(t)` urmat de `try_cross(L,t)` la 1, 2 și 9. Repetare refuzată după succes, recuperare la termen și după salt, cerere nouă pe aceeași zonă sau alta și refuz al lease-ului vechi. |
| T04 | Două ordini forțate și 32 de curse libere per build. Câștigurile observate au fost 1 pentru trecere și 33 pentru expirare în fiecare build. Tick-ul viitor și tick-ul vechi sunt refuzate. |
| T05 | Livrare prematură refuzată, zero ocupanți fizici după ieșire, zonă păstrată după deadline, copii identice livrate în ambele ordini și o singură eliberare. |
| T06 | Replay-ul stărilor 1–8. Starea fizică a lui A supraviețuiește eliberării defecte. Oracolul constată exact A și B în Z1 la a doua intrare. |
| T07 | Același prefix fără eliberare la expirare. B rămâne în așteptare cât A este oprit și după ieșirea fizică. Intră după confirmare, iar oracolul verifică acordul ocupanților cu tabela pe tot traseul. |
| T08 | Tururi ale dispecerului pe o zonă disputată și pe două zone distincte. Pe zona comună, ambii primesc grant și termină. Z2 se eliberează cât A rămâne imobilizat în Z1. Un tur separat confirmă rotația punctului de pornire. |
| T09 | Același agent reutilizat pe aceeași zonă și pe altă zonă cu număr de generație egal. Copia veche este respinsă în timpul traversării noi și după ieșirea nouă. Observația veche și rearmarea veche sunt respinse. Rearmarea validă funcționează și după reatribuirea zonei altui agent. |
| T10 | TTL zero, timp egal/descrescător, adunare fără overflow, ultimul deadline reprezentabil, două termene identice procesate integral, refuz la epuizarea generației. |
| T11 | ID-uri necunoscute, triplete greșite, generație zero, apeluri repetate ori în afara ordinii. Autorizarea singură păstrează șasiul înaintea liniei. Expirarea menține angajamentul și observația validă încheie ciclul. |
| T12 | În fiecare build, 8 serii cu granturi, autorizări și livrări concurente și recuperarea a două zone, plus cazul cu răspuns întârziat. Pentru toate cele 33 de istorice, oracolul secvențial găsește o ordine martor compatibilă cu precedența reală și cu fiecare snapshot. Controlează și respingerea unui snapshot parțial și a unui efect observat înaintea invocării. |

### Decizii de implementare și limite

- Tipurile C++ aleg ID-uri numerice de 32 de biți și tick/generație de 64 de biți. Validitatea unui ID depinde de apartenența la configurație. Hărțile ordonate oferă o ordine deterministă de servire. O singură instanță a dispecerului este condusă sincron de adaptor prin `serve_round(ttl)` la cerere sau eliberare și cât rămâne lucru eligibil. Dispecerul returnează granturile după deblocare pentru a permite livrarea de către adaptor.
- T12 folosește un oracol secvențial restrâns la fixture-urile probei. Cazul răspunsului întârziat folosește un client de test care amână raportarea răspunsului după commit. Traversările concurente și recuperarea sunt probe finite, cu intercalări observate. T04 acoperă ambele rezultate prin ordini forțate și consemnează distribuția cazurilor libere.
- Harness-ul simulează actuatorul și confirmările. Poziția fizică reflectă mișcarea comandată explicit de test. Probele rămân la nivelul protocolului și al concurenței rulate, iar dovezile TLC rămân pentru modelul finit E0. Rezultatul TSan se aplică execuțiilor observate.

**Verdict arhitect E1 în așteptare.** Arhitectul poate consemna aici `ACCEPTAT` sau `DE REMEDIAT` cu observațiile și criteriile de închidere. E2 urmează după verdict.
