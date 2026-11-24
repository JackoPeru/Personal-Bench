# NOEMA-100 — consegna definitiva post-fix

**Data:** 18 novembre 2026. **Stato:** accettazione software CPU/browser **PASS**; nessuno score ufficiale di un LLM reale certificato.

Questa ricevuta descrive il sorgente e gli artefatti **dopo** l'ultima correzione multiprocesso. Le ricevute precedenti, le copie v4, gli output browser v3 e tutti i manifest archiviati restano intatti e sono storici. Root: `C:\Users\matte\Desktop\Saas\benchmark` (`/saas/benchmark`).

## Identità della release

- Versione globale dataset: **1.2**. Test L01–L15: versione per-caso **1.3**.
- **100 casi unici**: R20, P20, D15, A15, L15, F10, I5; 12 fingerprint dei sorgenti registrati nel manifest, verificati contro i file reali.
- **Nuovo catalog SHA-256:** `da448acb59ec578dae17fa70c654e9064ea3f7ee4479a64039ce7acaf4207ca0`.
- File `benchmark/manifest.json`, SHA-256 **`f79872b08ca986d487d5b2c47fecf3db932875bfc88b93397265d5a63c1ee16d`**; `catalog_hash(100) == manifest.sha256`; `source_hashes() == manifest.grader_source_sha256`.
- Vecchio catalogo SHA-256 `13074003434801bdeb2484ebcfb44ac553de5b75de27d377dea05f51f294f828`, archiviato byte-identico in `benchmark/manifests/noema-v1.2-pre-finalization-13074003-seed100.json` (hash del file `56ec009e51495ca199865ef7950525fb674999b5bb23c9e3da72e21a032398bf`). Non è più il fingerprint del codice corrente.

## Difetti reali corretti durante l'ultimo intervento

1. **Startup recovery durante pubblicazione terminale.** Un owner rilasciava il lease OS prima di `Store.finish_run`; un secondo `BenchmarkRunner.start()` acquisiva il lease libero e marcava `interrupted` una run con tutti i risultati persistiti. Il commit terminale ora avviene **mentre il lease OS è ancora detenuto**. Il gate locale/`_active` viene liberato prima della pubblicazione dello stato, e i report si generano solo dopo aver rilasciato il lease globale. Riproduzione RED e nuova regressione GREEN con due connessioni SQLite e **un vero secondo processo Windows** in `tests/test_runner_finalization_lease.py`.
2. **Cancel persistito prima del risultato.** Una cancellazione remota fra checkpoint del runner e `record_result_and_event()` poteva inserire risultato ed evento dopo il cancel. `Store.record_result_and_event` ora acquisisce una transazione **`BEGIN IMMEDIATE`** e controlla il cancel persistito prima dell'INSERT; altrimenti solleva `ResultWriteCancelled`, intercettata dal runner per pubblicare `cancelled`, senza risultato o evento spurio. `False` resta riservato a un duplicato della chiave `(run_id,test_id,repetition)`.
3. **Evento orfano.** `Store.event()` rifiuta ora `run_id` non esistente mediante INSERT condizionale atomico, senza migrare né aprire il database produttivo.
4. **Score ufficiale prematuro.** Con tutti i 100 risultati già inseriti, una run ancora `queued/running/paused/cancelled/failed/interrupted` poteva essere classificata ufficiale. `reporting.summarize_run` e API list/detail/compare/overview applicano `capability_official=false` a ogni run non `completed`, mantenendo score numerico e coverage provvisori. JSON/CSV/HTML/PDF condividono la regola; le classifiche escludono run non completate.
5. **Compare che presentava mock come reale.** La pagina Compare riceve i modelli registrati e identifica `mock://local` indipendentemente dal nome dell'engine (`Mock-only`). Etichetta come sintetici throughput e TTFT ed evita la proclamazione di vincitori su dati mock.

I precedenti fix sono preservati: stale cancel/resume e queued claim CAS; `completed_keys` rilette solo **dopo** acquisizione lease; eventi `test_result` transazionali; controllo cross-process; preflight Docker prima delle richieste provider P/D; scrittura report atomica nella home isolata; tokenizer Long Context pubblico calibrato.

## Matrice conclusiva (PASS / FAIL / non eseguito)

| Controllo | Stato | Prova |
| --- | --- | --- |
| **Suite Python completa post-fix** | **PASS** | **342 test superati, 0 falliti, 1 warning, 7.656 subtest PASS, exit 0, 121,02 s**. `.validation/acceptance-recovery/full-pytest-post-finalization-da448acb.stdout.log` |
| Runner/finalizzazione/cancel multiprocesso | **PASS** | Nuova suite avversariale **14/14** mirati; `tests/test_runner_finalization_lease.py`; prova con subprocess reale e lease privato |
| SQLite CAS + cancel/write + evento orfano | **PASS** | **21/21** mirati, due Store e rollback forzati; `tests/test_result_event_cancel_race.py`, `tests/test_orphan_event_rejected.py`, CAS/eventi preesistenti |
| API/report status official completato | **PASS** | **30/30** regressioni mirate; `tests/test_official_requires_terminal.py`, `tests/test_reporting_isolation.py` |
| Compare provenienza mock | **PASS** | Node 4/4, TypeScript e Vite production build PASS; `frontend/tests/compare-mock-provenance.test.mjs`, log `.validation/acceptance-recovery/reconciliation-final-13074003/compare-mock-post-finalization.stdout.log` |
| Clean install isolata **v5** | **PASS** | **47/47 SHA identici**, installer exit 0 con `Start-Process`, `pip check` exit 0, nessun runtime originale copiato; ricevuta `clean-install-final-da448acb-v5/final-acceptance-summary.json` |
| CLI/API/static/SQLite copia v5 | **PASS** | CLI 100 ID; validate **65 verified, 35 unsupported, 0 failures** (exit 2 previsto); 13 HTTP 200 e asset byte-identici; 22 controlli SQLite; import ASGI senza DB di default |
| **Due run mock complete** | **PASS** | Due run **300 risultati ciascuna**, 600 risultati totali, 390 graded + 210 unsupported, 600 eventi `test_result`, nessun duplicato, quick_check=ok, FK integre |
| Export run mock JSON/CSV/HTML/PDF | **PASS** | JSON/CSV: 300 casi per run, HTML segnala SYNTHETIC/NOT OFFICIAL/coverage 65%, PDF nuovo con **7 pagine**, SHA-256 `ff5e1f34d004c26a3d6b82440c42cc028e1656e0f5c836a6506998cf2c2ea9e7` |
| **Edge finale sul nuovo bundle** | **PASS** | **17/17 workflow + 6/6 protocollo SSE**, zero errori console, HTTP inattesi o richieste esterne. Otto pannelli, responsive 320/390/768, interazioni, Compare, JSON/CSV/HTML/PDF download, mock N1/2/4/8 |
| PDF Edge, nuovo hash | **PASS** | Viewer mostra 7 pagine; pagine **1/4/7** catturate e ispezionate, leggibili. `frontend/.toolchain/test-data/final-pdf-v12-da448acb-v5` |
| Pause/resume/cancel tra app ASGI | **PASS** | **6/6** v5, due app SQLite indipendenti, pause con 1 risultato, resume con 2 distinti, cancel in-flight con 0 risultati, replay SSE coerente; cancel-to-terminal **0,062 s** |
| Prestazioni N=1/2/4/8 | **PASS solo synthetic** | Browser v5 verifica tutti i livelli; precedente fixture HTTP controllata ha 15 richieste e `actual_llm=false` (non throughput reale) |
| Tokenizer Long Context pubblico | **PASS limitato alla fonte** | Tokenizer ufficiale Qwen3.8 SHA `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`; holdout 1.500/1.500 entro ±10% |
| Git root, status e diff | **NON DISPONIBILE** | Git installato ma `.git` assente in root/antenati. `rev-parse` exit 128, `status --short` exit 128, `diff --stat` exit 129. Nessun init/checkout/reset/clean/commit |
| 35 P/D grader su Docker reale | **NON ESEGUITI** | Docker/daemon e cached image non disponibili nel perimetro autorizzato; restituiscono unsupported; preflight **nessuna chiamata al provider** |
| Throughput su GPU/LLM reale | **NON ESEGUITO** | Nessuna attestazione proprietario risorse; i numeri synthetic non sono score/intelligenza/tok/s di LLM reale |
| Tokenizer/chat template EXL3 custom servito | **NON ATTESTATO** | Il tokenizer pubblico non dimostra identità con TabbyAPI/EXL3 custom; token count serviti non certificati |
| Test di prodotto residui falliti | **0 FAIL confermati** | La full suite v5 è verde; i nuovi scenari prima RED sono corretti |

La vecchia full suite **318 PASS / 1 FAIL** riguardava l'asserzione L01 precedente ed è stata superata dall'esecuzione completa attuale di **342 PASS**. Nessun PASS è stato attribuito a verifiche Docker/GPU non eseguite.

## Prove verificabili finali

1. Audit catalogo, installazione v5, 342 pytest, due run mock, report e prestazioni sintetiche: `.validation/acceptance-recovery/reconciliation-final-13074003/audit-final-da448acb.json`, stato **`PASS_FINAL_POST_FIX_ACCEPTANCE`**; SHA `11faf07bf6ac7e004d357a4aebef69133fddc86ea119593273cef702cde7af23`.
2. Audit Edge **v5** 17/17+6/6, responsive, report, screenshot PDF e remote 6/6: `.validation/acceptance-recovery/reconciliation-final-13074003/audit-browser-v5-da448acb.json`, stato **`PASS_FINAL_EDGE_V5_AND_REMOTE`**; SHA `bb47ad16919aae9a5bcb58c743dacbfbf6d189cc3f9db062d5c931a5ad293962`.
3. Release isolata: `.validation/acceptance-recovery/clean-install-final-da448acb-v5/`; prova `final-acceptance-summary.json`; file SHA `snapshot-file-hashes.json`.
4. Run mock v5: `.validation/acceptance-recovery/synthetic-cli-v12-final-da448acb-v5/final-synthetic-acceptance.json`, con DB `data/noema.sqlite3` **solo dentro questa cartella temporanea** e report dentro `reports/`.
5. Browser v5: `frontend/.toolchain/test-data/final-postfix-da448acb-v5/one-browser-summary.json`, `e2e-report.json`, `protocol-browser-report.json`, `remote-control-report.json`, 22 screenshot workflow; PDF screenshot separati come sopra.
6. Comandi Git e codici uscita: `.validation/acceptance-recovery/reconciliation-final-13074003/git-final-{revparse,status,diff}.{stdout,stderr}.log`. Nessun commit creato perché manca il repository Git.

## SHA-256 sorgenti e bundle

| File | SHA-256 |
| --- | --- |
| `backend/core/runner.py` | `b87878fcb618f0fd3659e90a3e7585956e2a50ec0b1ce7a53dfaa3dff29c5ee2` |
| `backend/storage/db.py` | `34ce42e38ddd3cfcafef799ced1a6cbada491d71de1804c91772b348e83e0f44` |
| `backend/reporting.py` | `b414bc2d06ca996e593ee017fbc66254d367be1c31c487f904d48d4b03b68626` |
| `backend/api/app.py` | `1a743bc3b0cfd5337f2cc20064fa64bde2f3765c78db63a8758daca1cfab9e8d` |
| `frontend/src/pages.tsx` | `d2fac70ea9742e77cc7c68d77d2b9cf2c23efa8a2a2da35d88ffb97b91dd9b53` |
| `frontend/src/App.tsx` | `264f40e0f8d6b722cc44ce35ca64c34a2ec0a303763d465b8d786ed3f84785f8` |
| `frontend/dist/index.html` | `4a119de9482cf1b2643e6bf7af1de8dc663ea498b80068548d98bb9382e8cb45` |
| `frontend/dist/assets/index-C5YYz-ro.js` | `9d74b8b50560144ea078353afa9d41b4e7e50860407d8ae9334b9218351ea459` |
| `frontend/dist/assets/index-CvYKlhlC.css` | `bd8fa88bd564a434a8bb97c43bdf91dc2fc9eff0755d3f78afb72db584f58246` |
| `scripts/install.ps1` | `92df87671069eb60be3979b17d650bbd70aadbfca3d7d5848e53da31e33d0dc7` |

## Sicurezza e cleanup

Tutti i DB creati e i lock usati per validazione sono sotto `.validation/acceptance-recovery` oppure `frontend/.toolchain/test-data`. **Mai aperti, modificati o copiati** `data/noema.sqlite3` originario, `-wal`, `-shm` o lock produttivo. Non installati/avviati Docker, Podman o WSL. Nessuna inferenza LLM reale, nessuna modifica a TabbyAPI/GPU Manager. Nessun codice non attendibile prodotto da modelli eseguito direttamente sull'host.

I soli server temporanei `api-isolated.py`/`provider-isolated.py` sono stati avviati su **8893/8894** e poi terminati dopo verifica di command line/PID. Alla chiusura entrambe le porte temporanee sono libere; **8765** (Chat On Steroids) e **8000** (tunnel SSH) restano in ascolto con gli stessi PID osservati, **28340** e **39388**. Edge finale chiuso dopo screenshot.

## Comandi essenziali

Esempio per aprire NOEMA su **una home mock isolata** (non è autorizzazione a usare un provider GPU reale con lock privato):

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
$env:NOEMA_HOME = Join-Path (Get-Location).Path '.validation\acceptance-recovery\noema-manual-mock-home'
$env:NOEMA_INFERENCE_LOCK = Join-Path $env:NOEMA_HOME 'private-inference.lock'
.\.venv\Scripts\noema.exe --json list
.\.venv\Scripts\noema.exe --json validate
.\.venv\Scripts\noema.exe serve --host 127.0.0.1 --port 8893
```

La dashboard è raggiungibile su `http://127.0.0.1:8893`. `validate` restituisce **exit 2** finché 35 test P/D sono unsupported; è uno stato di copertura, non un fallimento dei relativi oracoli. Per riprodurre l'audit su file già presenti, senza browser/LLM:

```powershell
.\.venv\Scripts\python.exe -B .validation\acceptance-recovery\reconciliation-final-13074003\verify_da448acb_readonly.py
```

Questo verificatore è **ripetibile e di sola lettura**; la prova ha prodotto `PASS_READONLY_FINAL_DA448ACB` con 47/47 file, 342 pytest PASS, 13 API, browser 17+6, remote 6, 600 risultati sintetici e **zero scritture**. SHA-256 dello script: `1ab9f58e1ca65cfc10ba07e759a1c4d6606e9bf7682b17fa3cae6f10bd8ae274`. I due audit JSON rimangono immutati.

**Conclusione:** lo sviluppo e l'accettazione software autorizzati sono completi sulla release **da448acb**. La certificazione di 100 test con score ufficiale richiede esclusivamente capacità ambientali reali e autorizzazioni non disponibili, che non possono essere sostituite da mock.
