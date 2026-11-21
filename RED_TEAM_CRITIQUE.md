# Audit tehnic al arhitecturii TalOS · 15 noiembrie 2026

**Ordinea de arbitraj, de la severitate maximă:** ① expirarea lease-ului cu zona ocupată → ② fezabilitatea expertului și recuperarea în buclă închisă → ③ comparabilitatea curriculumurilor → ④ referința de viteză E4 → ⑤ coerența observației în Mixed-Reality → ⑥ observabilitatea vitezei → ⑦ controlul distilării. Numerele păstrează acest clasament în cele patru secțiuni tematice.

Auditul folosește deciziile din 14–15 noiembrie atunci când documentele păstrează variante istorice. Costurile sunt estimări punctuale de ore de lucru pentru un student, raportate la implementarea descrisă. Semnul indică diferența de efort. Timpul automat de antrenare nu intră în ore. Numai modificarea specificației de la ① intră în intervalul 15–20 noiembrie. [Decizii](DECIZII.md) · [Propunerea v0.2](PROPUNERE_ARHITECTURA.md) · [Alternative](ALTERNATIVE_ARHITECTURA.md)

## 1. ML-1, cele 56 de intrări și interfața ResidualOdomNet → PolicyNet

### ⑤ Același episod produce observații diferite în simulator și pe robot

**Risc.** Cele 56 de intrări se însumează corect (5 + 3 + 36 + 12). Problema apare la al patrulea vecin. În sim, acesta poate fi vizibil într-unul dintre cele 36 de sectoare chiar dacă lipsește din cele trei sloturi V2V. Pe robot, fasciculul fizic trece prin agentul virtual. Mai mult, ținta și vecinii depind de poziția robotului în harta comună. Dacă această poziție se recalculează cu estimatorul aflat în ablație, schimbarea estimatorului modifică și scena observată, și eventual arbitrul care numără coliziunile în E5.

**Alternativă.** Fixează un singur constructor de observații. La timpul scanării, exprimă ținta și vecinii în reperul șasiului, sortează vecinii după distanță cu ID pentru egalități și ia minimul dintre distanța fizică și distanța până la contururile virtuale pe fiecare rază, înainte de reducerea la 36 de sectoare. Folosește poziția din scan matching pe harta statică pentru aliniere și arbitraj în toate cele patru brațe E5. Doar viteza furnizată politicii se schimbă la comutarea rezidualului. În cele două câmpuri de comandă anterioară și în istoricul DAC intră comanda efectiv aplicată după shield. Verificare prin replay al unei scene cu patru vecini, inclusiv unul ascuns în spatele unui perete. Constructorul trebuie să păstreze distanța până la perete și aceleași trei sloturi la fiecare replay.

**Cost.** +4 h în semestrul 2 față de puntea care publică doar vecinii (2 h compunerea scanării, 1 h aliniere temporală, 1 h replay).  
**Verdict.** Blocker (schimba acum inainte de discutia cu profesorul)

### ⑥ O fereastră de 200 ms poate corespunde mai multor viteze reale

**Risc.** În linie dreaptă la viteză constantă, două rulări cu aceeași comandă și viteze diferite din cauza bateriei sau suprafeței pot avea aceleași accelerații și aceeași viteză unghiulară. Orientarea NDOF nu rezolvă ambiguitatea. Un MLP poate învăța media vitezelor văzute în calibrare. Zgomotul independent aplicat stării din simulator nu reproduce o asemenea eroare persistentă. E4 poate arăta un RMSE global bun, iar E5 poate pierde sistematic marja de oprire.

**Alternativă.** Păstrează nominalul, Ridge și MLP-ul cu aceeași fereastră cauzală la 50 Hz. Compară erorile separat pe paliere de comandă și în tranzitorii, cu baterie/suprafață ținute deoparte. Estimează pe rulările de calibrare abaterea persistentă pe palier și întârzierea la schimbarea comenzii. Reaplică aceste erori pe segmente în simulator pentru un test în buclă închisă cu PolicyNet înghețată. Dacă MLP-ul nu depășește Ridge pe traseele rezervate, folosește Ridge în brațul cu rezidual și raportează limita observată.

**Cost.** +2 h în semestrul 2 față de raportarea RMSE agregat (1 h segmentare, 1 h replay).  
**Verdict.** Optimizare (se poate ajusta la implementare)

## 2. Curriculum, expert Ackermann și Behavioral Cloning

### ② Un expert imposibil de executat sau de imitat compromite toate etichetele

**Risc.** Proiecția unei viteze laterale ORCA pe o comandă de bracaj poate pierde separarea dintre agenți. Chiar cu Pure Pursuit, o prioritate decisă după un ID invizibil politicii poate eticheta situații local identice când cu „treci”, când cu „cedează”. Un MSE mic pe traiectoriile expertului nu testează ce face politica după prima abatere. E1 și E2 ar măsura parțial defectele demonstrațiilor, iar adaptarea ORCA consumă intervalul până la 5 decembrie. [Ross, Gordon și Bagnell, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

**Alternativă.** Alege acum Pure Pursuit pe trasee prestabilite, cu bracaj limitat și cedare determinată geometric, de exemplu prin marcarea unei căi principale identificabile din geometria intersecției în reperul ego. Pentru MVP folosește intersecții asimetrice și apropieri decalate. Rulează expertul prin același integrator Ackermann ca politica. Publică succesul, coliziunile și expirările de timp ale expertului pe aceleași scenarii ca ale studentului. Pe 5 decembrie livrează și un rollout autonom al BC pe semințe rezervate. Dacă erorile se acumulează, adaugă ulterior o singură rundă de reetichetare de către expert pe stări vizitate de o politică BC pilot. Împarte setul mărit identic între cele trei regimuri E1, păstrând testul separat.

**Cost.** Expert cu priorități și verificare în rollout 6 h față de 12 h bugetate pentru adaptarea și verificarea ORCA, **−6 h** până la 5 decembrie. Runda condițională de reetichetare costă **+2 h** după milestone.  
**Verdict.** Blocker (schimba acum inainte de discutia cu profesorul)

### ③ Filtrarea pe epoci confundă dificultatea cu bugetul de optimizare

**Risc.** Pentru un agent, distanța minimă între agenți nu are valoare. La contact, inversa distanței dintre contururi diverge. Dacă distanța se măsoară după rollout, expertul care cedează devreme poate face o intersecție dificilă să pară ușoară. În plus, o epocă pe subsetul admis are mai puțini pași decât una pe întregul set. „Epoci până la convergență” nu identifică efectul ordinii în E1.

**Alternativă.** În generator, calculează pentru fiecare episod distanța minimă dintre contururi pe traseele nominale parcurse fără cedare. Convertește apropierea în scor mărginit prin max(0, 1 − d_min/d_ref), cu d_ref egal cu o lungime de șasiu, d_min nenegativ și scor zero pentru solo. Fă media între acest scor, numărul de agenți scalat în [0,1] și amplitudinea perturbării scalată la maximul configurat. Separă episoadele înainte de eșantionarea cadrelor. Construiește o listă fixă de minibatch-uri, grupeaz-o pe treimi de dificultate și parcurge aceleași batch-uri ușor→greu, invers sau amestecat, apoi identic amestecat în etapa comună. Reține aceeași inițializare pentru fiecare triplet. Graficul PyTorch de pe 5 decembrie arată succesul în rollout în funcție de numărul de actualizări. Pentru E2, toate episoadele cu N=10 rămân în afara antrenării și selecției modelului.

**Cost.** +2 h față de filtrul pe prag (1 h scor și cazuri-limită, 1 h verificarea identității mostrelor și a numărului de actualizări).  
**Verdict.** Blocker (schimba acum inainte de discutia cu profesorul)

## 3. Distilarea 1a + 1b și referința LiDAR pentru E4

### ④ În viraj, viteza LiDAR-ului poate fi confundată cu derapajul șasiului

**Risc.** Un LiDAR montat la distanța longitudinală x de punctul modelului cinematic măsoară în viraj o componentă laterală suplimentară ω_z·x. Un estimator poate învăța această componentă ca derapaj. Două scanări la aproximativ 10 Hz constrâng deplasarea pe un interval. Interpolarea etichetei la 50–100 Hz creează aparența mai multor măsurători independente. Un coridor cu pereți paraleli constrânge slab translația de-a lungul său. Toate trei pot schimba clasamentul nominal/Ridge/MLP în E4.

**Alternativă.** Verifică punctul și reperul publicat de odometrie. Dacă pozițiile descriu senzorul, aplică extrinseca rigidă LiDAR–șasiu fiecărei poziții înainte de diferențiere, o singură dată. Pentru intervalul dintre două scanări, compară deplasarea LiDAR cu suma predicțiilor cauzale de viteză înmulțite cu Δt și rotite în același reper. Împărțirea erorii pe interval la durata sa dă o eroare de viteză medie. Folosește același operator pentru loss și pentru cele trei modele. Separă traseele întregi înainte de ferestruire, cu subseturi de calibrare imbricate K=5/10/20. Include repaus, drepte și viraje în ambele sensuri, lângă colțuri vizibile. Publică fracția de intervale respinse pentru scanări lipsă sau aliniere slabă și driftul la 10 s față de aceeași referință. Aceasta susține o afirmație de acord cu odometria LiDAR. Precizia absolută și variațiile de viteză între scanări rămân nedeterminate.

**Cost.** +4 h în semestrul 2 față de diferențiere și interpolare (1 h extrinsecă, 2 h comparație pe interval, 1 h controlul calității pe trasee).  
**Verdict.** Blocker (schimba acum inainte de discutia cu profesorul)

### ⑦ Un singur student distilat lasă controlul 1b incomplet

**Risc.** Diferența dintre cei doi profesori arată cât beneficiază profesorul de observații bogate. E3 nu măsoară cât din acel beneficiu ajunge la student. De exemplu, profesorul 1a poate frâna pentru al patrulea vecin când observația comprimată este compatibilă și cu accelerarea. Sub MSE, studentul poate produce o comandă intermediară.

**Alternativă.** Rulează același script de distilare încă o dată, cu ținte de la 1b. Compară S←1a cu S←1b la aceleași 56 de intrări, α, normalizare a acțiunilor, inițializare, batch-uri și număr de actualizări. Profesorii folosesc aceeași familie și capacitate comparabilă. S←1b față de studentul BC direct măsoară efectul supervizării de către profesor la observație fixă. Evaluează toate brațele pe aceleași rollout-uri inițiale și raportează separat episoadele dense. Cronometrează p50/p99 la batch 1 pe același backend i.MX95, cu preprocesarea raportată separat.

**Cost.** +1 h de lucru în semestrul 2 față de E3 propus și o rulare suplimentară de antrenare a studentului.  
**Verdict.** Optimizare (se poate ajusta la implementare)

## 4. PlusCal/TLA+, C++20, Rust sincron cu Loom și Safety Shield

### ① Expirarea lease-ului poate autoriza intrarea într-o zonă încă ocupată

**Risc.** A intră în Z₁ și se oprește. Lease-ul expiră, arbitrul acordă Z₁ lui B, iar B intră. Tabela de lease-uri a avut cel mult un titular în fiecare stare. Invarianta relevantă pentru E5, cel mult un șasiu în zonă, a fost totuși încălcată. În plus, un veto care comandă v=0 abia la frontieră lasă robotul open-loop să treacă de ea în timpul frânării. Ordinea canonică de achiziție nu rezolvă niciuna dintre situații.

**Alternativă.** Pentru 20 noiembrie modelează doi agenți și două zone. Separă acordarea de intrare, ocupare și eliberare. O autorizație expirată înainte de intrare se poate retrage numai după ce intrarea sub vechiul grant este exclusă. După intrare sau dacă poziția devine incertă, zona rămâne rezervată până la confirmarea ieșirii întregului șasiu. Leagă mesajele de generația grantului pentru a ignora confirmări vechi. În TLC verifică exclusivitatea ocupării, păstrează urma defectului „eliberează la expirare”, apoi rerulează după corecție. Verifică progresul condiționat de ieșirea agenților și livrarea confirmărilor. Un robot imobilizat în zonă produce blocaj controlat, înregistrat ca atare în E5. Acesta este criteriul go/no-go pentru specificație.

În implementările ulterioare, serializează tranziția arbitrului sub un mutex și redă aceeași urmă în C++20 și Rust sincron. În testele Loom folosește primitivele Loom și un ceas logic avansat explicit. ThreadSanitizer și Loom verifică aspecte ale implementării în execuțiile explorate. În ROS 2, verifică grantul înaintea unei linii de oprire plasate în amonte, cu marjă pentru întârzierea comenzii, eroarea de poziție și distanța de oprire măsurată la viteza maximă admisă în test. Păstrează rezervarea pe durata traversării. Verifică în E5 atât intrarea cu grant expirat, cât și oprirea după pierderea confirmării, folosind conturul vehiculului. [Documentația Loom](https://docs.rs/loom/latest/loom/)

**Cost.** +2 h până la 20 noiembrie față de modelul cu expirare simplă (1 h tranziții, 1 h contraexemplu și rerulare). Ulterior, +2 h pentru replay în cele două limbaje și +2 h în semestrul 2 pentru măsurarea și verificarea liniei de oprire.  
**Verdict.** Blocker (schimba acum inainte de discutia cu profesorul)
