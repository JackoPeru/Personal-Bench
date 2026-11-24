# NOEMA-100 — riconciliazione conclusiva delle prove

Data: **18 novembre 2026**. Repository esistente: `C:\Users\matte\Desktop\Saas\benchmark` (`/saas/benchmark`).

Questa ricevuta è **aggiuntiva**: non sostituisce e non modifica `VALIDATION_2026-11-18_V1.2.md` né `VALIDATION_2026-11-18_V1.2_FINAL_13074003.md`, i manifest precedenti o i log originali. I controlli non sono stati eseguiti su DB, provider, porte o GPU di produzione.

## Verdetto

**PASS per l'accettazione software CPU/browser e per la coerenza delle evidenze.** Non equivale a un benchmark LLM ufficiale 100/100. **NO-GO ambientale** per gli ulteriori 35 test coding senza Docker, per l'identità tokenizer del provider EXL3 custom e per la misurazione GPU reale senza autorizzazione.

Artefatto di riconciliazione indipendente:

- Script: `.validation/acceptance-recovery/reconciliation-final-13074003/audit_post_v4_reconciliation.py`
- Risultato: `.validation/acceptance-recovery/reconciliation-final-13074003/audit-post-v4-reconciliation.json`
- Stato del JSON: **`PASS_POST_V4_RECONCILIATION`**.
- SHA-256 del JSON: `967e57c8235497a92290142736d090206adbc86561ea4de48e390120fab64a7f`.
- SHA-256 dello script: `8a58f9050b5038980059db61a6b6d1676673496d6695f0ba9934a29f44d58ac0`.

Lo script ha letto esclusivamente snapshot, log, fixture browser, i due export e la **SQLite temporanea** `.validation/acceptance-recovery/synthetic-cli-v12-final-13074003/data/noema.sqlite3` in modalità sola lettura. Non ha avviato processi o aperto il DB produttivo. L'audit ha inizialmente rilevato un problema del *proprio lettore* di log, perché la redirezione di PowerShell 5.1 aveva scritto alcuni file in UTF-16LE anziché UTF-8. La lettura è stata adattata ai BOM e il controllo completo è ora PASS, senza modifica al prodotto.

## Matrice delle verifiche

| Ambito | Stato finale | Evidenza verificabile |
| --- | --- | --- |
| Identità catalogo, manifest e test | **PASS** | 100 ID univoci; dataset 1.2; 12 fingerprint sorgente identici a `source_hashes()`; `catalog_hash(100)` attuale coincide con il manifest |
| Clean install Windows v4 | **PASS** | `clean-install-final-13074003-v4/final-acceptance-summary.json`; 47/47 copie SHA identiche e nessun dato originario copiato |
| Installer e pip | **PASS** | Exit 0 con `Start-Process -Wait -PassThru` e `ExitCode`; `install-retry.stdout.log`, `pip-check.log` senza dipendenze rotte |
| CLI list | **PASS** | 100/100 ID distinti, exit 0, `final-cli-list.json` |
| CLI validate | **PASS parziale previsto** | 65 riferimenti verificati, 35 unsupported, 0 failure; exit **2 intenzionale** per copertura non totale |
| API/static/frontend v4 | **PASS** | 13 HTTP 200, bundle JS/CSS identici agli asset compilati, nessun outbound; `acceptance-evidence/final-api-smoke.json` |
| Contratti SQLite e controllo remoto | **PASS** | 22 controlli DB v4, due Store; `acceptance-evidence/run-controls-contract.json`; 6/6 remote pause/resume/cancel su due app ASGI da fixture v2 |
| Race `start`, due processi OS | **PASS già eseguito** | `tests/test_runner_multiprocess.py::test_separate_os_process_startup_never_interrupts_live_owner`: subprocess con SQLite/lease condivisi, owner non marcato interrupted; incluso nella suite completa precedente |
| Resume/claim/terminal/subprocess cancel | **PASS già eseguito** | `tests/test_runner_multiprocess.py`, `tests/test_runner_control_cas.py`, `tests/test_store_control_cas.py`; vecchi run focalizzati 22/22 e Store CAS 10/10; nessuna modifica pertinente successiva |
| Risultato ed evento atomici | **PASS già eseguito** | `tests/test_result_event_atomic.py`; stessa transazione SQLite, rollback se inserimento evento fallisce, duplicati ignorati solo sulla chiave composta |
| Preflight Docker prima del provider | **PASS già eseguito** | `tests/test_sandbox_preflight_provider.py`, test mirati 20 PASS; per P/D manca Docker => `unsupported` e **zero** chiamate provider, senza retry/billing |
| Long Context L01–L15 | **PASS per tokenizer pubblico** | 40/40 test contrattuali, 1.500/1.500 holdout entro ±10%, preflight +10%; tokenizer custom servito **non attestato** |
| Browser Edge finale | **PASS** | `frontend/.toolchain/test-data/final-postfix-13074003-v3/one-browser-summary.json`: workflow 17/17; protocol SSE 6/6; zero failures |
| Otto pannelli, interazioni, responsive | **PASS** | `e2e-report.json` e 22 screenshot; 320/390/768 px, modelli, credenziali, SSE, annullamento, risultati, compare, History, Settings |
| Browser console/HTTP/outbound | **PASS** | Zero errori console, HTTP inattesi e richieste esterne in fixture v3 |
| Download JSON/CSV/HTML/PDF | **PASS** | `e2e-report.json` e artefatti export; PDF scaricato direttamente in Edge |
| PDF report completo | **PASS** | 7 pagine e hash verificato; screenshot Edge pagine 1, 4, 7 presenti e già ispezionati visivamente |
| Due run mock, 100 × 3 × 2 | **PASS** | DB temporaneo read-only: due completed, 600 righe risultati, 390 graded, 210 unsupported, 600 eventi `test_result`, nessun duplicato, `quick_check=ok`, FK integre |
| Report dei due run | **PASS** | 300 record JSON e 300 righe CSV per ogni run; HTML di entrambi segnala SYNTHETIC/NOT OFFICIAL/65%; PDF JSON 7 pagine |
| Throughput N=1/2/4/8 | **PASS solo simulazione** | Fixture corrente browser con 4 livelli; `performance-http-synthetic.json` storico: 1+2+4+8=15 richieste SSE, `actual_llm=false` |
| Git root, status, diff | **NON DISPONIBILE** | Git 2.55.0 installato ma nessuna `.git` nella cartella o antenati; `rev-parse` e `status` exit 128, `diff` exit 129. Non sono stati eseguiti init/reset/checkout/clean/commit |
| Prestazioni su GPU reale e 35 grader Docker | **NON ESEGUITE** | Escluse dai vincoli e dall'ambiente; nessuna attestazione di ownership GPU o Docker utilizzabile |
| Suite completa pytest interamente verde *dopo* l'ultima asserzione | **NON ESEGUITA** | Ultimo full: 318 PASS, 1 FAIL di sola aspettativa Long Context, 7.656 subtest PASS; il test errato è stato corretto e rieseguito singolarmente: 1 PASS |

La voce `NON ESEGUITA` non è un PASS. Le prove PASS precedenti sono state riutilizzate soltanto per sorgenti runtime invariati.

## Verifica dei fix multiprocesso

- `BenchmarkRunner.start()` tenta la riconciliazione degli orphan solo detenendo il lease OS. Un secondo processo di avvio non può interrompere un owner ancora attivo.
- `_execute()` acquisisce il lease e **poi** rilegge run, manifest e `completed_keys`; il claim queued→running più evento `started` è transazionale. Un contender non proprietario non riscrive un terminale altrui.
- `Store.apply_control`, `resume_if_stopped`, `finish_run` applicano CAS e transazioni `BEGIN IMMEDIATE`. Stale cancel/resume e cancel/complete concorrenti non producono stati terminali contraddittori.
- `Store.record_result_and_event` committa risultato e evento insieme; i duplicati su `(run_id,test_id,repetition)` non producono un secondo evento, e violazioni di altri vincoli SQL non sono mascherate.
- Le prove comprendono **due Store/connessioni indipendenti**, un **subprocess reale** che tenta `start` mentre un altro owner è attivo, e un **subprocess reale** controllato durante il commit terminale; non sono limitate alle coroutine della stessa istanza.

## Provenienza degli score

I due run sintetici hanno ciascuno **300 risultati registrati / 195 graded / 105 unsupported**: coverage **0,65**, `capability_official=false`. Sono dati di test del software, non misure di capacità degli LLM. Il modello `mock://local` non produce intelligenza misurabile; i dati N=1/2/4/8 non vanno interpretati come throughput delle GPU. L'HTTP simulator del test prestazionale può restituire `token_source=provider`, ma `validation_provenance.actual_llm=false`: è un *provider di prova*.

Per L01–L15 il `tokenizer.json` pubblico Qwen3.8-27B ha SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`; l'identità effettiva del tokenizer/chat template del servizio EXL3 resta **non verificata**, pertanto non si dichiara accuratezza assoluta dei token serviti.

Il frontend mostra lo stato **Synthetic / Provisional / Official** e la copertura usando `raw.manifest`/`raw.summary`. Il messaggio Docker aggiornato dice espressamente che il backend **non** chiama il provider P/D se il daemon o l'immagine mancano. Il bundle finale contiene questa copy ed è stato eseguito nel test Edge v3.

## Integrità dei file principali

| Artefatto | SHA-256 |
| --- | --- |
| Catalog fingerprint logico | `13074003434801bdeb2484ebcfb44ac553de5b75de27d377dea05f51f294f828` |
| `benchmark/manifest.json` (hash del file) | `56ec009e51495ca199865ef7950525fb674999b5bb23c9e3da72e21a032398bf` |
| `backend/core/runner.py` | `a197767f5a0a6dd8861d9d8164b647976967d38c146156027cce0a039b9068f7` |
| `backend/storage/db.py` | `dcad49255c7e66e8174aeda079b66e56e1230da832da4e0f6f6d48becf3ecace` |
| `backend/reporting.py` | `204fced82ef7aa49dde94379c1f29054ffe627dc12121e11a6032197a10ae393` |
| `backend/core/resource_lock.py` | `91c28b7be3a8df8a8acb78f8102639afc2be74df781deb68000d14c140221f09` |
| `benchmark/long_context.py` | `c9f7df0acace3587538ea06800a85a174ef184bc916739b0a1228a1bc42b0e80` |
| `frontend/src/pages.tsx` | `952d9ccd92cc564594016c36b8b52d065ea9a987238576f3940f6b4f3bad4445` |
| `frontend/dist/assets/index-BbGtfWZZ.js` | `f736f612fb7fba1abd15f1b555401993f267197aa28514684ea228b7bc8fa4da` |
| `frontend/dist/assets/index-CvYKlhlC.css` | `bd8fa88bd564a434a8bb97c43bdf91dc2fc9eff0755d3f78afb72db584f58246` |
| `scripts/install.ps1` | `92df87671069eb60be3979b17d650bbd70aadbfca3d7d5848e53da31e33d0dc7` |
| Report sintetico JSON run, PDF 7 pagine | `7924698d3d7624317900fc7d5cdbf490ba8c770cf282c9ab117360dd8759298c` |

## Sicurezza, isolamento e processi

- `NOEMA_HOME` e `NOEMA_INFERENCE_LOCK` sono stati indirizzati ad ambienti privati per le prove. Import ASGI e `pip check` della clean install v4 non hanno creato né letto il DB originario.
- L'unico DB aperto dal nuovo audit è nella cartella temporanea delle run sintetiche, in modalità SQLite `mode=ro`.
- Nessuna modifica a `data/noema.sqlite3`, `-wal`, `-shm`, TabbyAPI, GPU Manager, Docker, Podman, WSL o codice LLM non attendibile sull'host.
- Gli helper Python delle porte temporanee **8893/8894** erano già stati fermati dopo verifica di command line; il controllo conclusivo non rileva listener residui.
- I listener **8765** (Chat On Steroids, PID 28340) e **8000** (tunnel SSH, PID 39388) sono rimasti operativi. Non sono stati terminati o riconfigurati.

## Comandi d'uso essenziali

Dal percorso di progetto, in PowerShell, per una nuova home isolata e prove **solo CPU/mock**:

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
$env:NOEMA_HOME = Join-Path (Get-Location).Path '.validation\acceptance-recovery\noema-user-home'
$env:NOEMA_INFERENCE_LOCK = Join-Path $env:NOEMA_HOME 'private-inference.lock'
.\.venv\Scripts\noema.exe --json list
.\.venv\Scripts\noema.exe --json validate
.\.venv\Scripts\noema.exe serve --host 127.0.0.1 --port 8893
```

`validate` può terminare con exit **2** finché i 35 casi P/D non hanno un vero sandbox Docker. La porta 8893 era libera alla chiusura dell'audit. Il lock privato illustrato è per una sessione *isolata solo mock*; **non** bypassare la serializzazione/attestazione delle risorse GPU per eseguire modelli reali.

## Risultato conclusivo

La consegna software autorizzata è **verificata e riproducibile**, senza riavviare inutilmente il browser o una full suite già eseguita. Nessun difetto prodotto aggiuntivo è stato riprodotto nella riconciliazione. Restano limitazioni **esterne e dichiarate**, non un punteggio ufficiale simulato.
