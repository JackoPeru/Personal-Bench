# NOEMA-100 — ricevuta finale di validazione

**Data:** 18 novembre 2026  
**Stato:** software validato nei limiti CPU/offline descritti sotto. **Non** è una certificazione di benchmark LLM reale o di score ufficiale 100/100.

## Identità congelata

- Repository di lavoro: `C:\Users\matte\Desktop\Saas\benchmark` (alias strumenti `/saas/benchmark`).
- Dataset globale: **1.2**; **100 casi univoci**, seed di riferimento **100**.
- SHA-256 catalogo: `13074003434801bdeb2484ebcfb44ac553de5b75de27d377dea05f51f294f828`.
- Distribuzione: 20 Reasoning, 20 Programming, 15 Debugging, 15 Agentic, 15 Long Context, 10 Reliability, 5 Instruction Following.
- Casi L01–L15: versione **per-caso 1.3** (calibrazione token); il dataset nel suo complesso resta 1.2.
- Verifica attuale: `catalog_hash(100) == benchmark/manifest.json.sha256` e `source_hashes() == manifest.grader_source_sha256` per tutti i **12** sorgenti registrati, **PASS**.
- Manifest pre-correzioni preservato in `benchmark/manifests/noema-v1.2-pre-atomic-calibration-ce16736a-seed100.json`; non sovrascritti gli altri archivi e le ricevute storiche.

## Correzioni effettivamente applicate

1. **Race concorrenti:** CAS SQLite con `BEGIN IMMEDIATE` per controlli, resume e stati terminali; lease di inferenza prima della lettura autorevole dei completati; claim queued atomico; contender non proprietario non modifica uno stato terminale. Riprodotti e corretti stale cancel, doppio resume, queued/start/cancel e fallimenti del contender.
2. **Consistenza risultato/evento:** `record_result_and_event` committa entrambi nella stessa transazione, con `ON CONFLICT(run_id,test_id,repetition) DO NOTHING`. Nessun evento `test_result` senza risultato persistito; errori NOT NULL/FK non vengono silenziati.
3. **Sandbox:** preflight Docker/immagine prima della chiamata provider per P/D. Senza daemon o immagine locale, restituisce **unsupported** senza consumare chiamate LLM; nessuna esecuzione di codice generato sull'host.
4. **Isolamento:** override `NOEMA_INFERENCE_LOCK` per test privati; cartella predefinita dei report derivata dallo Store; output JSON/CSV/HTML/PDF scritto su file temporaneo nella stessa cartella e pubblicato con `os.replace`.
5. **Long Context:** prompt L01–L15 ricalibrati, deterministici, con preflight conservativo target +10%, senza dipendenza tokenizer a runtime.
6. **Dashboard:** otto schermate, etichette synthetic/provisional/official basate su campi backend; avvisi Docker coerenti con il preflight; conferma distinta per il test prestazionale; export PDF in Results; comunicazione esplicita che il provider può essere remoto e che il mock non misura prestazioni reali.
7. **Installazione Windows:** `scripts/install.ps1` valuta il codice d'uscita di pip invece di considerare stderr non fatale un errore di installazione.

## Prove automatiche e concorrenti

| Ambito | Esito osservato |
| --- | --- |
| Suite pytest completa prima dell'ultimo aggiornamento di asserzione | **318 passed, 1 failed**, 7.656 subtest PASS; il fallimento era un'aspettativa obsoleta sul volume L01 |
| Singolo test dopo correzione dell'asserzione | **1 passed**; *non* si attribuisce un nuovo full green alla suite completa |
| Contratti Long Context e tokenizer pubblico | **40/40 PASS** |
| Preflight Docker, report isolation, evento atomico, private lease | **37/37 PASS** |
| Runner controllo CAS, inclusi subprocess | **22/22 PASS** mirati |
| Store controllo CAS su due connessioni | **10/10 PASS** mirati |
| Installazione v4, prova controlli SQLite locale | **22/22 PASS** |
| TypeScript `tsc -b` e Vite build | **exit 0 / exit 0** (1.580 moduli) |
| API/statici in clean install v4 | **13 HTTP 200**, asset byte-identici, nessun outbound |
| Import ASGI con home di default e privata nella copia v4 | **PASS**, senza creare il DB di default |
| Browser Microsoft Edge, workflow | **17/17 PASS**, 22 screenshot, console e HTTP inattesi **0** |
| Browser Microsoft Edge, protocollo SSE native/JSON | **6/6 PASS**, errori console **0**, richieste esterne **0** |
| Due app ASGI, pause/resume/cancel da altra istanza | **6/6 PASS** in fixture v2; cancellazione in volo 0,046 s |

I controlli più costosi precedenti sono riutilizzati poiché l'ultima modifica al prodotto ha interessato solo la copy `frontend/src/pages.tsx`; la nuova build e l'intero browser E2E sono stati ripetuti sulla versione finale.

### Installazione completamente isolata v4

Percorso: `.validation/acceptance-recovery/clean-install-final-13074003-v4/`

- **47/47** file sorgenti/statici copiati con SHA-256 identici all'origine, esclusi `.venv`, `data`, `reports` di produzione.
- Installer exit **0** nella prova con codice di uscita nativo verificato; `pip check`: **No broken requirements found**.
- `noema --json list`: **100 casi**, exit **0**.
- `noema --json validate`: **65 verified**, **35 unsupported** per Docker, **0 failures**, exit **2 previsto** per supporto parziale.
- Contratti API, statici e import tutti PASS.
- Ricevuta: `clean-install-final-13074003-v4/final-acceptance-summary.json`.
- Altri dettagli: `snapshot-file-hashes.json`, `acceptance-evidence/final-api-smoke.json`, `acceptance-evidence/run-controls-contract.json`, `acceptance-evidence/test-exit-summary.json`.

La prima invocazione v4 da una shell padre con `ErrorActionPreference=Stop` ha intercettato stderr del processo PowerShell; la ripetizione tramite `Start-Process -Wait` ha restituito **exit 0**. Le prove CLI/API qui riportate sono state eseguite dopo questa installazione completata.

### Due run end-to-end CPU sintetici, 100 casi × 3 ripetizioni

Prova: `.validation/acceptance-recovery/synthetic-cli-v12-final-13074003/final-synthetic-acceptance.json`.

- Protocolli **JSON** e **native** su due run distinti, ciascuno 300 risultati: **195 graded, 105 unsupported**, coverage **65%**.
- In totale: **600 risultati**, **600 eventi test_result**, nessuna duplicazione, SQLite `quick_check=ok` e `foreign_key_check=[]`.
- Comparazione fra protocolli diversi correttamente **incompatibile**.
- Score **non ufficiale**; sorgente `mock://local`, senza inferenza LLM/GPU.
- CSV/JSON/HTML/PDF esportati. PDF del run JSON: **7 pagine**, SHA-256 `7924698d3d7624317900fc7d5cdbf490ba8c770cf282c9ab117360dd8759298c`. Le etichette mostrano **NOT OFFICIAL / SYNTHETIC**, coverage e punteggio provisional.

### Browser finale v3

Prove: `frontend/.toolchain/test-data/final-postfix-13074003-v3/`.

- `one-browser-summary.json` registra workflow **17/17**, protocol **6/6**, zero failure e chiusura Edge; dati nuovi e DB isolato, senza riuso dei run v2.
- Verificati ricerca, paginazione, test visibili, credenziali, modello, creazione run e SSE, comparazioni, report JSON/CSV/HTML/PDF, performance **mock** N=1/2/4/8, cancel in-flight, History, Settings e responsive **320/390/768**.
- Render report PDF nel **medesimo** Edge: screenshot delle pagine **1, 4, 7** in `frontend/.toolchain/test-data/final-pdf-v12-13074003-v3/`; ispezione visiva eseguita, senza clipping evidente sulle pagine campione.
- Un precedente run v2 si era fermato esclusivamente per un selettore Playwright ambiguo; selettore corretto **solo nella fixture v3**, senza rimuovere le due conferme UI.
- La richiesta `GET /api/runs` della fixture v3 ha confermato presenza effettiva dei campi `summary` (coverage/capability_official) e `manifest.synthetic` usati per etichettare gli score.

### Tokenizer ufficiale pubblico, non il provider custom

Tokenizer acquisito da `Qwen/Qwen3.8-27B` ufficiale: SHA-256 del `tokenizer.json` **`0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`**.

- Seed 100: L01–L15 nei budget nominali ~8k, 16k, 32k, 64k.
- Holdout **100 seed**, 15 casi per seed: **1.500/1.500** entro ±10%; deviazione minima **−1,7375%**, massima **+5,225%**.
- Prova: `.validation/acceptance-recovery/tokenizer-qwen38/qwen38-calibration-holdout-100seed.json`.
- **Limite:** conteggi sul prompt raw con tokenizer pubblico. Identità del tokenizer, del chat template e dei token effettivi del provider custom Qwen3.8 EXL3/Tabby **non attestata**. Non usare questi numeri come certificazione del token count servito.

## Hash dell'ultima build e dei sorgenti principali

| File | SHA-256 |
| --- | --- |
| `backend/core/runner.py` | `a197767f5a0a6dd8861d9d8164b647976967d38c146156027cce0a039b9068f7` |
| `backend/storage/db.py` | `dcad49255c7e66e8174aeda079b66e56e1230da832da4e0f6f6d48becf3ecace` |
| `backend/reporting.py` | `204fced82ef7aa49dde94379c1f29054ffe627dc12121e11a6032197a10ae393` |
| `backend/core/resource_lock.py` | `91c28b7be3a8df8a8acb78f8102639afc2be74df781deb68000d14c140221f09` |
| `benchmark/long_context.py` | `c9f7df0acace3587538ea06800a85a174ef184bc916739b0a1228a1bc42b0e80` |
| `frontend/src/pages.tsx` | `952d9ccd92cc564594016c36b8b52d065ea9a987238576f3940f6b4f3bad4445` |
| `frontend/src/api.ts` | `c76ec3585cc4f4fed9ef76049d7fe8a51388305229101105c61bbcfb5e48916c` |
| `frontend/src/App.tsx` | `6b8a2674c35beb268c4c0d4689234183c823da0cb09ba593d4033ddef9d28e51` |
| `scripts/install.ps1` | `92df87671069eb60be3979b17d650bd70aadbfca3d7d5848e53da31e33d0dc7` |
| `frontend/dist/index.html` | `918f1a9ab9d6a284cb85fa8ce1c91029cb4a45370f6cda1325d92541976d7306` |
| `frontend/dist/assets/index-BbGtfWZZ.js` | `f736f612fb7fba1abd15f1b555401993f267197aa28514684ea228b7bc8fa4da` |
| `frontend/dist/assets/index-CvYKlhlC.css` | `bd8fa88bd564a434a8bb97c43bdf91dc2fc9eff0755d3f78afb72db584f58246` |

## Sicurezza, blocchi e conclusione

- I server CPU temporanei sulle porte **8893/8894** sono stati terminati dopo averne verificato PID e command line; Edge chiuso.
- I listener protetti **8000** (tunnel SSH) e **8765** (Chat On Steroids) sono rimasti attivi con gli stessi PID osservati; non sono stati modificati.
- Nessuna lettura/scrittura del DB originario `data/noema.sqlite3`, dei suoi WAL/SHM o del lock produttivo. Nessuna inferenza reale GPU, cambio a TabbyAPI/GPU Manager, esecuzione Docker o codice non attendibile sull'host.
- **35 casi Programming/Debugging restano unsupported** finché non sono disponibili Docker daemon e immagine cached `python:3.12-alpine`; non è stato concesso installarli o avviarli per questa certificazione.
- **N=1/2/4/8** misurato soltanto tramite mock: **non** rappresenta throughput/TTFT di modelli reali.
- **Score ufficiale del modello: non ottenuto**. Per ottenerlo servono esecuzione reale autorizzata, sandbox P/D valido, copertura 100% e tokenizer/provider attestati.
- Questa cartella di lavoro e il suo genitore non contengono **`.git`**: `git status`/diff/commit non sono disponibili; il controllo di integrità è tramite fingerprint, manifest e inventory SHA.

**Decisione:** nessuna prova software prevista nel perimetro CPU/browser rimane incompleta. Resta un **NO-GO ambientale** per certificare 100/100 e prestazioni reali, non un PASS inventato.

## Riproduzione minima, su home isolata

Eseguire questi comandi dalla root del repository in PowerShell, usando un percorso nuovo e privato:

```powershell
$env:NOEMA_HOME = (Resolve-Path '.validation\acceptance-recovery\clean-install-final-13074003-v4\runtime-home').Path
$env:NOEMA_INFERENCE_LOCK = Join-Path $env:NOEMA_HOME 'private-inference.lock'
.\.venv\Scripts\noema.exe --json list
.\.venv\Scripts\noema.exe --json validate
```

L'ultimo comando termina con codice **2** perché **35** test P/D sono unsupported, non perché 35 grader abbiano fallito. Per l'audit della clean install:

```powershell
.\.venv\Scripts\python.exe -B .validation\acceptance-recovery\reconciliation-final-13074003\audit_clean_install_v4.py
```

La ricevuta storica `docs/VALIDATION_2026-11-18_V1.2.md` riguarda il precedente fingerprint e resta invariata.
