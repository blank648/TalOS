# TalOS · Verificare punctuală a arhitecturii v0.3

## 1. Expertul la o zonă cu trei sau mai mulți agenți

La patru intrări echidistante, fiecare agent poate avea pe cineva în dreapta. Toți cedează. Chiar și pentru trei agenți, „egal la ε” nu definește clase de egalitate tranzitive. Decalarea pornirilor reduce frecvența problemei, dar frânarea poate reface simetria. Cu observații ego perfect simetrice, orice regulă deterministă produce aceeași decizie pentru toți.

**Decizie.** Pentru MVP, folosește o intersecție cu un reper geometric asimetric, vizibil în cele 36 de sectoare de pe fiecare apropiere. Numerotează intrările în sens orar de la acel reper. Dintre capetele de coloană ajunse în zona de apropiere, trece cel de pe intrarea cu rang minim. Ceilalți așteaptă până la ieșirea întregului șasiu. Pe aceeași bandă trece primul în sensul de mers. Rangul comun dă un unic câștigător chiar și la oprire simultană. Pentru episoade finite, progresul presupune că traversarea și degajarea ieșirii sunt posibile.

**Condiție de acceptare.** În generator, admite la aceeași decizie numai scene în care fiecare candidat recunoaște reperul și localizează toate celelalte capete de coloană în cele trei sloturi de vecini. Aplică verificarea și la N=10, unde un vecin fără conflict poate ocupa un slot. Testează sosiri simultane pe trei și patru intrări, cu ID-urile permutate. Restricția se raportează ca limită a scenariilor E1/E2. **Cost estimat +2 h** pentru geometrie, rang și teste. **Verdict: Blocker.**

## 2. Expertul și Safety Shield

**Da.** Un expert care frânează abia la intrarea în intersecție poate produce etichete „avansează” dincolo de punctul în care shield-ul trebuie deja să intervină. Invers, o pierdere de grant invizibilă în cele 56 de intrări ar atribui etichete diferite aceleiași observații.

**Decizie.** Generează demonstrații cu un arbitru nominal sincron în simulator. Acesta acordă zona câștigătorului geometric de la §1. Expertul frânează suficient de devreme pentru a opri la aceeași linie ca în E5, trece cu grant valid, păstrează zona după trecerea liniei și o eliberează când a ieșit și spatele șasiului. Înregistrează comanda aplicată ca etichetă BC. În decembrie marja de oprire este un parametru al simulatorului, calibrat pe robot în semestrul 2. Rezervă pierderile de mesaje și expirările anormale pentru probele shield-ului. În E5 păstrează aceeași politică înghețată în ambele brațe și numără intervențiile pe apropieri nominale. **Cost estimat +2 h** pentru arbitru și replay-ul cedare–oprire–reluare, reutilizând rangul din §1. **Verdict: Blocker.**

## 3. Bugetul unui singur student

Cele șapte corecții însumează **+13 h net** față de v0.2, **+15 h cu DAgger**. Repartizarea este +2 h până la 20 noiembrie, −4 h în sprintul până la 5 decembrie (−6 expert, +2 curriculum), +2 h ulterior pentru replay C++/Rust și +13 h în semestrul 2 (4 Mixed-Reality, 6 E4, 1 E3, 2 linia de oprire). Cele +4 h din §1–2 consumă exact economia sprintului. §4 detaliază munca formală deja bugetată.

**Decizie.** Calendarul rămâne fezabil condiționat de existența celor +2 h înainte de go/no-go și de rezervarea efortului ulterior. Totalul revizuit este **+17 h obligatorii**, plus 2 h condiționale. §6 nu cuantifică disponibilitatea studentului. Programează replay-ul odată cu implementările ICLP și păstrează în ianuarie–februarie doar rulările E1/E2 deja prevăzute. Dacă sesiunea consumă rezerva, **taie întâi runda DAgger** și raportează degradarea BC în rollout. Cost de replanificare **0 h**, economie **2 h** dacă runda ar fi fost activată. **Verdict: Optimizare.**

## 4. Go/no-go la 20 noiembrie · structura PlusCal

**Risc.** Dacă ocuparea fizică se deduce din tabela arbitrului, eliberarea incorectă șterge chiar dovada că A este încă în zonă. TLC poate accepta defectul.

- **Stare minimă.** Agenți A/B, zone Z₁/Z₂, inițial libere. Pe zonă păstrează faza FREE/RESERVED/OCCUPIED, titularul, generația și un bit de expirare. Pe agent păstrează zona cerută, tokenul local (zonă, generație) și poziția discretă înaintea liniei / în traversare / complet ieșit. Confirmările de ieșire în așteptare conțin agent, zonă și generație. Folosește un număr finit de cereri, cu generații distincte pe zonă pe durata testului. Ocupanții se deduc exclusiv din pozițiile agenților.
- **Acțiuni.** Cerere → acordare pe zonă liberă → trecerea liniei cu token curent și valid → ieșire fizică → livrarea confirmării potrivite și eliberare. Modelează trecerea liniei și angajarea OCCUPIED într-un pas atomic explicit. Expirarea este un eveniment logic independent. Retrage RESERVED numai după invalidarea tokenului local înaintea liniei. În OCCUPIED, expirarea păstrează titularul. O confirmare veche nu modifică grantul curent. Pentru acest defect este suficient ca fiecare agent să ceară câte o zonă la un moment dat.
- **Invariante și probă.** Verifică domeniile, cel mult un ocupant fizic pe zonă și concordanța fiecărui ocupant cu titularul OCCUPIED. În modelul defect, expirarea eliberează tabela fără să miște șasiul. Rulează întâi invarianta fizică singură pentru a obține urma **A intră → expiră → B primește → B intră cu A încă prezent**. Reactivează toate invariantele după corecție. Progresul este o proprietate temporală, condiționată de ieșirea titularului, livrarea confirmării și servirea cererii. **Go** cere urma salvată și rerularea corectată fără încălcări în modelul finit. **Cost estimat +0 h** peste cele +2 h deja bugetate pentru corecția specificației. **Verdict: Blocker.**
