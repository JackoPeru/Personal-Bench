# NOEMA-100 — Dataset Hard v2.0, verifica conclusiva

**Data:** 18 novembre 2026  
**Repository:** `C:\Users\matte\Desktop\Saas\benchmark` (`/saas/benchmark`)  
**Stato:** **PASS accettazione software CPU/mock/browser**; test P/D reali in Docker **non eseguiti** finché AMD SVM non è attivato nel BIOS. **Nessuno score ufficiale di LLM reale** ottenuto durante questa revisione.

## Identità della nuova versione

- Dataset globale: **2.0**; 100 ID univoci invariati: **R20, P20, D15, A15, L15, F10, I5**.
- Fingerprint catalogo corrente:
  `084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3`.
- SHA-256 del file `benchmark/manifest.json`:
  `aadce7d59a4a36c1d52855cfe0e3dbdf90cf79a9e5492ed1c66c2c8ac89255e6`.
- L'identità della versione è verificata con `catalog_hash(100)` e tutti i **12** fingerprint di sorgenti `source_hashes()`.
- Il dataset precedente v1.2 aveva SHA
  `da448acb59ec578dae17fa70c654e9064ea3f7ee4479a64039ce7acaf4207ca0`. Il vecchio manifest è stato conservato, senza modifiche, in
  `benchmark/manifests/noema-v1.2-pre-hardness-revision-da448acb-seed100.json`; i **7 generatori originali**, inventario SHA e i 100 prompt seed100 precedenti sono conservati in
  `.validation/acceptance-recovery/hardness-v2/baseline-source/`,
  `baseline-source-inventory.json`, `baseline-public-seed100.json`.

**Compatibilità:** i punteggi ottenuti con v1.2 e v2.0 **non sono direttamente confrontabili**. Stessi modelli/seeds/protocollo non rendono equivalenti due cataloghi con prompt, oracoli e grading differenti.

## Aumento effettivo della complessità

Il 27B ha ottenuto un risultato di saturazione sui 65 test senza Docker, secondo la prova dell'utente; non è stata rieseguita un'inferenza reale durante questa modifica. I cambiamenti sono **sostanziali nel lavoro richiesto**, non un'applicazione di penalità artificiali.

| Categoria | N. | Revisione del contenuto |
| --- | ---: | --- |
| **Reasoning** | 20 | Ricerca combinatoria e vincoli dipendenti, deduzioni multistep, tie-break e oracoli esatti. Per 17 famiglie confrontabili: crescita **mediana ~8× dello spazio dei candidati**, non del punteggio di un LLM |
| **Programming** | 20 | Algoritmi con aggiornamenti/interrogazioni, grafi pesati con chiavi, parsing, DP e invarianti. **12 hidden test per caso**, prima 8; test avversariali contro risposte costanti |
| **Debugging** | 15 | Correzione di **tre difetti interagenti** per caso; prove hidden e mutanti che implementano soltanto correzioni parziali |
| **Agentic** | 15 | Permessi, finestre temporali, stati intermedi, budget, conflitti e piani dipendenti; reference plan fino a 14 azioni |
| **Long Context** | 15 | Doppie catene di evidenze temporali, decoy e revisioni contraddittorie con budget nominale ~8K/16K/32K/64K preservato |
| **Reliability** | 10 | Evidenze contraddittorie, sottodeterminazione, inferenza esatta di vincoli e astensione corretta |
| **Instruction Following** | 5 | Output altamente composizionali: vincoli interdipendenti, priorità esplicite, trasformazioni e verifica formale dell'output |

L'audit `.validation/acceptance-recovery/hardness-v2/hardness-delta-final.json` ha attestato:

- **100/100 prompt pubblici cambiati**, **100/100 versioni per-caso aggiornate**, **100/100 classificate hard/expert**.
- 100 ID invariati, nessuna categoria eliminata.
- Per tutte le **65** categorie non-P/D, riferimento esatto con `score=1.0`; la risposta volutamente errata non ottiene `score=1.0`.
- Per P/D le reference sono verificate tramite controlli CPU su **codice scritto e revisionato nel repository** e bridge Docker simulato; **non** è stato eseguito codice generato da LLM sull'host.
- I limiti del tokenizer Qwen pubblico sono distinti dai token effettivi del provider EXL3 custom: non è attestata la loro identità.

SHA-256 dell'audit difficoltà:
`1494a020fcdadd20bbfde20c81e192da645ec21bb8714b90d8c42aeed65ec7f7`.

## Matrice di verifica finale

| Controllo | Stato | Evidenza |
| --- | --- | --- |
| Full pytest sul dataset 2.0 | **PASS** | **468 passed, 0 failed, 1 warning, 9.668 subtest PASS**, exit 0 in **310,44 s**; `.validation/acceptance-recovery/hardness-v2/full-pytest-hard-v20-after-legacy-fix.stdout.log` |
| Migrazione dei vecchi test P/D, sandbox e API | **PASS** | P/D 8 test e 1.775 subtest; sandbox/API 21 test e 115 subtest. L'esecuzione iniziale full da 466 PASS/21 FAIL era stata bloccata esclusivamente da test v1 obsoleti e da un errore d'indentazione: corretti e poi **full rieseguita verde** |
| Integrità catalogo e oracoli | **PASS** | Manifest 2.0, SHA concordanti, 100 ID univoci, audit 100 prompt cambiati, prove indipendenti su P/D/R/A/L/F/I |
| Long Context | **PASS sul tokenizer pubblico** | Contratto e oracoli 60/60, holdout 1.500/1.500 entro ±10% rispetto a Qwen pubblico; non attesta il tokenizer EXL3 custom servito |
| Nuova clean install isolata | **PASS** | **47/47 file SHA identici**, installer exit0, pip check exit0, CLI 100/100 ID; `.validation/acceptance-recovery/hardness-v2/clean-install-hard-v20-084edc80-v2/clean-acceptance-v20.json` |
| Validazione CLI senza Docker | **PASS parziale previsto** | **65 verified, 35 unsupported, 0 failures**, exit 2 perché il daemon è indisponibile. Nessuna chiamata al provider P/D senza sandbox |
| Backend API + asset frontend | **PASS** | 13 HTTP 200, file statici byte-identici al bundle nuovo, no chiamate esterne |
| SQLite e CAS in copia pulita | **PASS** | 22 controlli con due Store/connessioni, WAL, migrazione e priorità di cancellazione |
| Due run CPU mock complete | **PASS come test software** | 2 × 300 risultati, 390 graded + 210 unsupported, 600 eventi `test_result`, nessun duplicato, integrità FK e `quick_check=ok`. Coverage 65%, `capability_official=false` |
| Export JSON/CSV/HTML/PDF | **PASS** | 300 righe per report CSV di ciascuna run, report HTML/JSON, PDF 7 pagine; etichette NOT OFFICIAL/SYNTHETIC |
| Microsoft Edge, workflow v2.0 | **PASS** | **17/17**: otto viste, esplorazione prompt, modelli, run+SSE, scoring, comparazione, esportazioni, performance mock N1/2/4/8, cancellazione, responsive 320/390/768, zero errori console/HTTP inattesi |
| Microsoft Edge, tool protocol | **PASS** | **6/6**: A05 con **7 operazioni** tanto native quanto JSON SSE e `score=1.0`; incompatibilità native-vs-JSON riconosciuta; richieste esterne 0 |
| PDF Edge | **PASS** | Viewer mostra **7 pagine**; screenshot di **1/4/7** catturati e ispezionati |
| Run di un vero LLM sul dataset 2.0 | **NON ESEGUITO** | Nessun modello o GPU reale usato. Non è dimostrato che il 27B fallisca più spesso: occorre ripetere il benchmark con la versione 2.0 |
| P/D 35 grader in Docker Linux reale | **NON ESEGUITI** | Windows ha Docker Desktop/WSL2 installati ma **AMD SVM ancora disabilitato**; Docker daemon non operativo |
| Git status e diff | **NON DISPONIBILE** | Nessuna `.git` nella root e antenati. `git rev-parse` exit128, `git status --short` exit128 e `git diff --stat` exit129. Non è stato creato un nuovo repository/commit |

## Evidenze e integrità dei report

Root delle nuove prove:
`.validation/acceptance-recovery/hardness-v2/`

- **Clean install finale:** `clean-install-hard-v20-084edc80-v2/`, file `clean-acceptance-v20.json`. SHA-256 ricevuta `1e0f65567b944e83bbd3b43c72d52fc51cd1e8012dfafc94a958ef749e9e7b`.
- **Mock 2 × 300:** `synthetic-cli-hard-v20-084edc80/final-synthetic-acceptance.json`, report sotto `synthetic-cli-hard-v20-084edc80/reports/`.
- **Edge finale:** `frontend/.toolchain/test-data/hardness-v2-final-084edc80-v3/one-browser-summary.json`, report `e2e-report.json`, `protocol-browser-report.json`, screenshot e download. SHA-256 summary `bd775c8445d0adcef8fea62287658641fbd8c73a25fbd276baaf6b13c9c49746`.
- **PDF nuova versione:** `frontend/.toolchain/test-data/final-pdf-hard-v20-084edc80-v3/page-01-first.png`, `page-04-middle.png`, `page-07-last.png`; visualizzazione e contatore pagine verificati.
- **Verificatore ripetibile di sola lettura:** `.validation/acceptance-recovery/hardness-v2/verify_release_v20_readonly.py`; risultato osservato **`PASS_READONLY_NOEMA_HARD_V20`**, controlla il catalogo, i backup, i 47 file, 468 pytest, API, mock SQLite/CSV/PDF e 17+6 browser senza aprire il DB produttivo. SHA script `72e1e73dd6d4f0dbd74251dd277b101595b616e1dfb3687349d04473a3d5d0e9`.

### Hash sorgenti principali

| File | SHA-256 |
| --- | --- |
| `backend/core/catalog.py` | `fc805e3d82d83458754acadd9af08ca2baf6bee2ae811cf153c07de6fb0704f8` |
| `benchmark/reasoning.py` | `95dc66023f9df6f502801d1bc1d97d62f950ad9869c34c0786d5ed58630ec2f3` |
| `benchmark/programming.py` | `e8049fffff26a34e3d3a7f029ad6e12d58590f808f3c8a7a21e2d3435a16107e` |
| `benchmark/debugging.py` | `04e7bf32d8b139248e847539973e885fea5daefb2a8761564c8ebcbe947147ca` |
| `benchmark/agentic.py` | `435555b4f5b02f3e0e8af5865d0fd571eda08c9a90ce760cc80b46ff6144d574` |
| `benchmark/long_context.py` | `6e6e74b56819e7b66099febd60fb0dce2f72b56ac684bdc29675bfd669b45a06` |
| `benchmark/reliability.py` | `6cdce4ffedb003e79422ecb3049638f1e5dba2ceed3c693aad8cbaaec73128db` |
| `benchmark/instruction_following.py` | `1198a7ee9377ca084d0609941a094c744cd00c2874b0eab8975bbafeecadf608` |
| `frontend/dist/assets/index-ssgkUUKr.js` | `a92a09297a247df1057cc4e436439fb1a05f22181c2cd6f4eb10919779af6d35` |

## Limiti esterni e sicurezza

- WSL2 e Docker Desktop sono stati installati per il PC Windows ma il firmware segnala `VirtualizationFirmwareEnabled=False`; il motore Docker Linux non è avviabile. **Per i 35 P/D l'esito resta unsupported**, non graded, e il preflight evita chiamate al provider finché manca il sandbox.
- L'utente può abilitare manualmente **ASUS BIOS → Advanced → CPU Configuration → SVM Mode = Enabled → F10 Save & Reboot**, poi eseguire lo script predisposto `.validation/acceptance-recovery/wsl-docker-setup/validate-noema-100-after-reboot.ps1`, che verifica immagine `python:3.12-alpine`, daemon, isolamento e **100 reference test**. Non dichiarare 100/100 certificati finché non esiste una ricevuta reale `PASS_ALL_100_REFERENCE_TESTS`.
- Nessun codice modello eseguito direttamente sull'host. Le prove Programming/Debugging fuori Docker usano soltanto funzioni trusted scritte nel repository e/o bridge simulato con allowlist. Nessuna inferenza GPU senza attestazione del proprietario.
- I processi di prova HTTP su porte 8893/8894 sono stati chiusi dopo verifica della command line. I servizi protetti su **8000/8765** non sono stati toccati. Nessun accesso al DB originario `data/noema.sqlite3` o ai relativi WAL/SHM.
- Il tokenizer pubblico Qwen3.8 (SHA `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`) non certifica i conteggi serviti da EXL3 custom/Tabby.
- Gli score mock `100.0/100` su 65% di casi graded sono **provisional/synthetic**, non ufficiali e non una misura di intelligenza.

## Comandi essenziali

Verificare nuovamente l'integrità v2.0, senza eseguire modello, browser o Docker:

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
.\.venv\Scripts\python.exe -B .validation\acceptance-recovery\hardness-v2\verify_release_v20_readonly.py
```

Avviare la dashboard su una porta libera per una **home mock di prova**:

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
$env:NOEMA_HOME = Join-Path (Get-Location).Path '.validation\acceptance-recovery\hard-v20-user-home'
$env:NOEMA_INFERENCE_LOCK = Join-Path $env:NOEMA_HOME 'private-inference.lock'
.\.venv\Scripts\noema.exe serve --host 127.0.0.1 --port 8893
```

Aprire `http://127.0.0.1:8893`. La home e il lock privati di questo esempio sono solo per fixture mock isolate; con LLM veri rispettare il lock condiviso e l'attestazione di ownership GPU. Per verificare localmente i grader dopo l'abilitazione BIOS:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.validation\acceptance-recovery\wsl-docker-setup\validate-noema-100-after-reboot.ps1'
```

**Decisione finale:** la release **NOEMA-100 Hard 2.0** ha un nuovo catalogo di 100 problemi più impegnativi, un grading software verificato e un'accettazione CPU/mock/browser interamente PASS. **La capacità discriminante empirica sul 27B è da misurare**, così come l'eseguibilità reale dei 35 grader P/D dopo la modifica BIOS necessaria. Non attribuire a nessuna di queste due attività non eseguite un PASS.
