# AEGIS · Predare pentru review arhitectural

**E0 · ÎN REVIEW · 22 noiembrie 2026.** Contractul comun și cele 12 scenarii de acceptare sunt pregătite. Rerularea TLC reproduce contraexemplul și rezultatul corecției. Verdictul arhitectului este deschis. E1 și E2 sunt fazele de implementare. [Contract și matrice](../CONTRACT_E0.md) · [Propuneri în plan](../PLAN_AEGIS.md#predare-e0-din-22-noiembrie--propuneri-în-review)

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
shasum -a 256 -c iclp/referat/e0-2026-11-22/SHA256SUMS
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

## Decizii solicitate arhitectului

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

**Verdict arhitect E0: în așteptare.** După review, arhitectul consemnează aici `ACCEPTAT` sau `DE REMEDIAT`, cu observațiile și criteriile de închidere.
