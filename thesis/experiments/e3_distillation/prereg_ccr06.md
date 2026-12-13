# CCR-06 · Preregistrare E3-SIM

Adrian a aprobat CCR-06 pe 2026-12-13. Verdict ASTRA **APPROVE WITH REVISIONS**. Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu. Referințele istorice sunt `b87974e` (baza CCR-06), `3203085` (UBC/C2), `81a50a7` (milestone C1) și `189bc8e` (main la CCR-05).

Experimentul are statutul **E3-SIM pe D2 înghețat**. Validarea hardware `R-STEER` / `i.MX95` se tratează separat în Sem. 2.

## Intrări înghețate și precedență

Căile sunt relative la `thesis/`.

| Intrare | SHA-256 |
|---|---|
| `data/d2/manifest.json` | `11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16` |
| `data/d2/norm.json` | `5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb` |
| `experiments/e1_curriculum/ccr05_scenarios.json` | `b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224` |
| `experiments/e1_curriculum/prereg_ccr05.md` | `6275515522e38c56ae1c93ef3d76e86b4a5edfc3840b78a486e839a80f6dc8a6` |

Commitul A conține exclusiv această preregistrare și este strămoș strict al fiecărui commit de execuție oficială. Înainte de prima scriere oficială verificăm precedența, hashurile intrărilor și absența destinațiilor `runs/e3*` și `results/e3*` din istoricul Git, index și disc. Destinațiile oficiale sunt `runs/e3` și `results/e3`. Fiecare rulare consemnează commitul de execuție, commitul A, SHA-256 al preregistrării și proveniența intrărilor înghețate.

## Normalizare și mască

Folosim `data/d2/norm.json` înghețat pentru `obs56`. Aplicăm exclusiv masca `[3]` după z-score, cu `z[..., 3] = 0` pentru `obs56[3]` și cu `obs56[0]` activ. Transformarea se aplică la antrenare și inferență pentru toate cele patru modele noi, pe `obs56[:8]` pentru T1a și pe `obs56` pentru T1b, S←1a și S←1b.

- `scan360` se convertește în metri float32 (`mm / 1000`). Calculăm media și abaterea standard populațională globală în float64 exclusiv pe razele `scan_mm < 6000` din D2/train (μ ≈ 1,333228 m, σ ≈ 1,089221 m). Cele două canale sunt `[dist_std, is_saturated]`. Pentru `scan_mm == 6000` punem `dist_std = 0` și `is_saturated = 1`. În celelalte poziții folosim z-score și `is_saturated = 0`. Deplasăm circular ambele canale cu +5 raze, mutând raza `i` la `(i + 5) % 360` pentru alinierea sectorului frontal de 0° conform `talos_core/src/geometry.cpp:92–99`.
- `nbrs_all` folosește `valid = (nbrs_all[..., 4] >= 1) & (nbrs_all[..., 4] <= 4)` și `padding_mask = ~valid`. Standardizăm separat `(Δx, Δy, Δvx, Δvy)` pe toate sloturile valide reunite din D2/train. Adăugăm rangul ca one-hot de lungime 4 și `relevant` binar, pentru 9 caracteristici. Readucem la zero toate caracteristicile sloturilor invalide după transformare și le excludem din atenție prin `src_key_padding_mask`. Token-urile de vecini T1a nu au embedding pozițional, pentru invarianță la permutarea sloturilor împreună cu masca.

Publicăm statisticile privilegiate în `runs/e3/norm_privileged.json` cu SHA-256, verificat la consum. Privilegiul efectiv al T1a cuprinde scanarea curată fără zgomot `scan360`, setul `nbrs_all` de până la 9 vecini cu rang geometric și encoderul aferent.

## Arhitecturi înghețate · MODEL-1

- **Teacher-1a (T1a), 551.202 parametri.** Ego + țintă folosesc `Linear 8→128`. LiDAR folosește `Conv1d 2→32 k=10 s=10`, GELU și `Conv1d 32→128 k=4 s=4`, cu ieșire `9×128` și embedding unghiular învățat `9×128`. Vecinii folosesc `Linear 9→128` pe cel mult 9 sloturi, fără embedding pozițional. Un Transformer pre-LN cu 4 straturi, `d=128`, 4 capete, `FFN=256`, GELU și `dropout=0` procesează token-urile. Capul `LayerNorm + Linear 128→2` citește token-ul ego permanent valid. Ieșirile folosesc `sigmoid` pentru viteză și `tanh` pentru bracaj.
- **Teacher-1b (T1b), 550.338 parametri.** Folosește aceeași structură cu două schimbări. Pe cele 36 de sectoare LiDAR din `obs56` aplică `Conv1d 1→32 k=1 s=1`, GELU și `Conv1d 32→128 k=4 s=4`, cu același embedding unghiular `9×128`. Folosește `Linear 4→128` pe cel mult 3 sloturi V2V și embedding de slot `3×128`. Diferența de capacitate este de 0,157%, sub pragul de 20%.
- **S←1a și S←1b, câte 15.682 parametri.** Refolosesc `PolicyNet` din CCR-05, cu MLP `56→128→64→2`, ReLU și ieșiri `sigmoid` / `tanh`.

## Antrenare și distilare online

Executăm determinist pe CPU în FP32 toate cele 20 de antrenări, câte una pentru fiecare combinație dintre T1a, T1b, S←1a, S←1b și `s ∈ {0, 1, 2, 3, 4}`. Toate ajung la `u = 3603`, inclusiv dacă T1a ≤ T1b. Folosim planul `Uniform` din D2 la `B = 256`, `|L| = 1.201`, `U = 3.603` și `batch_seed = init_seed = s`. Pentru fiecare rulare verificăm egalitatea exactă a `batch_multiset_hash`, `batch_sequence_hash` și `consumed_indices` cu brațul `Uniform` din CCR-05 pentru aceeași sămânță.

Folosim `AdamW(lr=1e-3, wd=1e-4)`, buget fix și acțiuni normalizate cu `v_max=0.50` și `delta_max=0.4614`. Profesorii optimizează MSE față de etichetele curate ale expertului. Pentru fiecare Student folosim online profesorul corespunzător de la aceeași sămânță și `u = 3603`, înghețat cu `eval()` și `requires_grad=False`. Verificăm SHA-256 al checkpoint-ului profesorului înainte și după distilare.

`L = 0,5·MSE(u_S, u_T) + 0,5·MSE(u_S, u_exp)`.

Resetăm `torch.manual_seed(s)` imediat înainte de instanțierea Studentului. Verificăm `initial_weights_sha256` identic cu `BC_Uniform` din CCR-05 pentru ambele familii Student și toate cele cinci semințe.

Exportăm toate cele 10 checkpoint-uri finale Student prin `RawObsPolicy.export_onnx`, opset 17, cu `obs56` brut la intrare și acțiuni fizice la ieșire. Verificăm cu ONNX Runtime `max_abs_err <= 1e-5` la batch 1 și la batch dinamic.

## Adaptor privat SIM-1 și evaluare

T1a citește intrările privilegiate printr-un canal auxiliar privat și opțional. Refolosim `_neighbor_frames` la timpul scanării și cuantizarea DATA-1 `np.rint(scan_m * 1000).astype(np.uint16)` pe scanarea curată existentă. Păstrăm ZOH între scanări pentru geometrie și actualizăm blocul propriu ego la fiecare tick. Traficul include vehiculele colizionate și exclude vehiculele terminate cu succes. Adaptorul face zero extrageri RNG și oferă rețelei zero acces la `lease`, `arbiter`, informații viitoare sau etichete. Semnăturile publice `PolicyFn` și `PolicyContext` rămân intacte.

Rulăm `{BC, T1a, T1b, S←1a, S←1b} × {0, 1, 2, 3, 4}` la `u = 3603`, în modurile `passthrough` (primar) și `aegis_z1_follow` (secundar). Fiecare combinație parcurge loturile CCR-05 în ordinea din `ccr05_scenarios.json`, cu 50 de episoade la N=2, 50 la N=5 și 80 la N=10, pentru un total de 9.000. Transmitem listele înghețate direct evaluatorului și înregistrăm proveniența și perechile `(n_agents, seed)` efectiv evaluate în ordine.

BC reutilizează checkpoint-urile `Uniform` finale din CCR-05. Verificăm paritatea episod cu episod cu CCR-05 în `passthrough` la N=2/5/10 și cu C3-02 în ambele moduri E3 la N=5/10, loturile disponibile în C3-02. Verificăm cheia scenariului și egalitatea succesului fizic, a abaterii de admisibilitate, a primului contact, a deadlock-ului și a timeout-ului. Verificăm și contoarele de veto pentru referința C3-02.

## Metrici și contrast primar RQ2

Succesul fizic presupune că toți agenții sosesc fără coliziune până la `T_max(N) = 30 + 9N` secunde. Numitorul rămâne fix pe lot, inclusiv pentru episoadele care încalcă admisibilitatea. Raportăm separat succesul fizic, `succes ∧ admisibil`, `admissibility_violation`, primul contact (`wall`, `robot_robot` sau `simultaneous` la primul tick cu ambele tipuri de contact), deadlock și timeout.

Timpul normalizat este media rapoartelor dintre timpul politicii și timpul expertului CCR-05 până la ultima sosire, pe scenariile cu succes fizic pentru ambele. Raportăm `eligible_pairs` și marcăm timpul neevaluabil pentru zero perechi. Raportăm `veto_tick_rate` ca fracția apelurilor active ale politicii în care scutul a redus viteza conform C3-02 și `veto_episode_rate` ca fracția episoadelor cu cel puțin un veto.

Contrastul primar unic este **RQ2**, `Δ_RQ2 = Succ_{N=5}^{pass}(S←1a) − Succ_{N=5}^{pass}(S←1b)`, în puncte procentuale la `u = 3603`. Publicăm în ordine cele cinci diferențe pereche pe sămânță și media lor. Pentru IC 95% bootstrap percentilă pereche reeșantionăm cu înlocuire cinci indici de sămânță în fiecare dintre cele 10.000 de replicări cu `numpy.random.default_rng(0)`. Limitele sunt percentilele 2,5 și 97,5 ale mediilor replicate. Verdictul este `avantaj` dacă `lo > 0`, `dezavantaj` dacă `hi < 0` și `neconcludent` în rest. Rezultatele negative și neconcludente închid DoD cu `PASS` dacă verificările de protocol trec.
