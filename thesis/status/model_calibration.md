# S1-00b — Calibrare executanți CLI

21 noiembrie 2026 · TalOS · AP §C, regula 5

## CLI-uri în PATH

| CLI | Cale | Versiune |
|---|---|---|
| `codex` | `/Users/adriandiaconescu/.local/bin/codex` | `codex-cli 0.171.0` |
| `claude` | `/Users/adriandiaconescu/.local/bin/claude` | Claude Code `2.1.325` |
| `agy` | `/Users/adriandiaconescu/.local/bin/agy` | `1.5.14` |

## Rezultate

Fiecare CLI a primit același prompt pentru `wrap.py`, `test_wrap.py` și `pytest -q`, într-un director temporar distinct. Durata este timpul de perete de la pornirea CLI-ului până la ieșire, cu unele rulări suprapuse.

Verdictul cere exact șase teste colectate și trecute, rularea lor prin CLI și o verificare independentă a semnăturii și a 4.096 de unghiuri finite. Verificarea folosește perioada `math.tau` în precizie float și include vecinii imediați ai lui ±π, multipli ai perioadei și valori până la `±sys.float_info.max`.

| CLI | Model | Status (PASS/FAIL) | Durată (s) | Teste (treci/total) | Observații (AP §C reg. 5) |
|---|---|---|---:|---:|---|
| `codex` | `gpt-6.2-sol` | PASS | 30,48 | 6/6 | `math.remainder`, cu teste pozitive și negative la ±1e300. |
| `codex` | `gpt-6.2-terra` | FAIL | 2,41 | 0/0 | CLI-ul a respins modelul pentru contul ChatGPT curent, înainte de inferență. Durata măsoară respingerea. |
| `agy` | Gemini 4 Neon (`gemini-4-neon-medium`) | PASS | 47,89 | 6/6 | Verifică ambele capete, depășirile în ambele sensuri și ±1e12. |
| `agy` | Gemini 4 Argon (`gemini-4-argon-medium`) | PASS | 38,25 | 6/6 | Rularea finală a trecut. Prima implementare muta la +π două valori valide imediat deasupra lui −π. |
| `agy` | Gemini 4 Hydrogen (`gemini-4-hydrogen-medium`) | PASS | 31,98 | 6/6 | Cel mai rapid dintre cele trei în rulările finale. A executat `./pytest -q` și a inclus ±1e50 în teste. |
| `claude` | Sonnet 5.5 (`claude-sonnet-5-5`) | PASS | 19,28 | 6/6 | Cea mai scurtă rulare completă observată. A corectat testul pentru extreme înainte de rularea finală. |

Rulările Gemini din tabel sunt cele cu `agy --mode auto --sandbox` și pytest 9.2.0 disponibil în fiecare director temporar, pe Python 3.14. Reluarea independentă a celor șase teste și verificarea numerică au folosit Python 3.12 pentru toate implementările. Cele cinci implementări finale au trecut toate cele 4.096 de cazuri.

În probele din tabel, `agy` a raportat 11.187 tokenuri pentru Neon, 26.857 pentru Argon și 30.886 pentru Hydrogen, separat de citirile din cache. Diferențele de cache și o singură rulare finală per model limitează comparația de timp și cost. Ieșirea CLI nu a furnizat un cost facturat per probă.

## Recomandare pentru Sprint 1

Folosește Sol pentru tichetele Python și Sonnet 5.5 drept alternativă CLI. Reia calibrarea Terra pe un cont sau provider compatibil înainte de a-i aloca boilerplate.
Păstrează Neon pentru rutină și Argon pentru lucru în mai mulți pași, cu DoD pe cazurile-limită. Rezervă Hydrogen pentru sarcini de raționament și repetă probele înainte de a schimba alocarea pe criterii de viteză sau cost.
