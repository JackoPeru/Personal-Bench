# NOEMA-100 — Secondo audit indipendente e correzioni (22 novembre 2026)

## Contratto di integrità

Workspace Windows: `C:\Users\matte\Desktop\Saas\benchmark`.
Dataset installato: `2.0`, fingerprint immutabile:
`084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3`.

Questa revisione non modifica generatori, oracle, grader originali, `benchmark/manifest.json`, `backend/core/catalog.py`, `backend/core/runner.py`, `backend/core/scoring.py`, `sandbox/runner.py`, `backend/core/resource_lock.py`, risultati preesistenti, né dipendenze Python. Le modifiche sono collocate nei moduli runtime e in test CPU isolati. Gli hash iniziali dei 13 sorgenti protetti si trovano in `.validation/acceptance-recovery/audit-round2-20261122/frozen-before.json`.

## Difetti nuovi trovati e interventi

| ID | Gravità | Difetto riprodotto | Correzione |
| --- | --- | --- | --- |
| B01 | Alta | Run con SHA runner fittizio completato nonostante mismatch; fingerprint letto dal manifest ma non controllato prima dell'inferenza | `runner_runtime` rifiuta un runtime sorgente discordante prima di creare il provider; i vecchi manifest senza fingerprint restano leggibili e riprendibili, ma non certificati per il ranking |
| B02 | Alta | Frame SSE con frammenti di credenziale o testo Unicode escaped potevano persistere porzioni identificabili della API key | Diagnostica in presenza di chiave redatta senza salvare payload raw ricostruibili; regressioni SSE/HTTP CPU, no credenziali reali |
| B03 | Media | `<tool_call>` citato in un testo esplicativo veniva interpretato come comando e poteva attivare un tool del benchmark | Parser accetta invocazioni wrapper standalone, non citazioni incorporate in prosa |
| B04 | Alta | Provenienza del runtime copriva solo runner/scoring; versione dell'adattatore provider e sandbox non attestata | Quattro SHA-256 per `runner_runtime`, `scoring_runtime`, `provider_openai`, `sandbox_runtime`; vecchi manifest a due/tre chiavi restano consultabili ma non sono certificati come confrontabili |
| B05 | Media | `send_seed=True` cambia il payload del provider ma il comparatore considerava run con `send_seed=False` equivalenti | Politica `send_seed` congelata nel manifest e confrontata esplicitamente senza bloccare il legittimo confronto tra modelli diversi |
| B06 | Alta | Uno score grader 2.0 poteva produrre capability superiore a 100 e `capability_official=True`; valori infiniti/testuali potevano corrompere i report | Controllo dei punteggi validi [0,1], diagnostica `invalid_grade_score`, non ufficialità e non comparabilità; supported-only esclude valori invalidi; semantica numerica del capability storico valida preservata; report robusti con JSON finito |
| B07 | Media | `queued -> paused` non emetteva evento SSE e la UI poteva rimanere con run ancora attivo | Stato e singolo evento `paused` scritti atomicamente; regression TestClient/SQLite, rollback e idempotenza |
| B08 | Media | `runner.start()` caricava solo i 10.000 run più recenti: il più vecchio in coda poteva restare orfano | `Store.queued_run_ids()` esaustivo, ordinato dal più vecchio |
| B09 | Media | `/api/performance` verificava solo gli ultimi 10.000 run: un queued più vecchio poteva consentire benchmark paralleli non pianificati | `Store.has_pending_runs()` tramite query EXISTS senza limite; blocco prestazioni se esistono queued/running |
| B10 | Media | Se un produttore esterno salvava un run in coda dopo l'avvio e moriva prima di notificare la queue in memoria, il run rimaneva bloccato | Worker locale riscopre periodicamente run queued duraturi quando idle, usa lease OS e CAS già esistenti per evitare duplicati |
| B11 | Alta | Terminazione SSE del run A poteva sovrascrivere il dettaglio del run B attualmente selezionato nel frontend | Guardie sull'ID selezionato nelle risposte asincrone; ResultsPage non visualizza mai dettagli per un run diverso dal selettore |
| B12 | Media | Overview ignorava i ranking omogenei già calcolati dall'API | Mostra soltanto la classifica della coorte verificata corrente e avvisa quando non esiste; le coorti storiche non vengono mischiate |
| B13 | Alta | Il programma valutato da Docker poteva emettere marker stderr e terminare 124/152 per ottenere un falso timeout non valutato | Nuovo `sandbox/runner_runtime.py`, indipendente dal file congelato: solo il watchdog osservato dall'host attribuisce timeout. Marker/exit code controllabili dal modello sono errori valutati, non timeout. La CLI/API collega al nuovo sandbox il grading P/D senza eseguire codice modello sull'host |
| B14 | Media | `/models/discover` aveva timeout per singola lettura, non una deadline totale, e body HTTP illimitato | `discover_models` usa deadline assoluta e limiti su bytes/body, numero modelli e lunghezza ID |
| B15 | Media | La UI trasformava uno score invalido 2.0 in 2% e troncava capability 101% a 100%, mascherando dati corrotti | Conversioni separate: score test strettamente 0..1, percentuali capability 0..100, valori fuori intervallo mostrati come non disponibili, senza alterare SQLite |

## Limiti delle prove

La validazione automatica usa provider HTTP simulati, Python/SQLite in directory temporanee, `httpx.MockTransport`, `TestClient`, mock Docker/Popen e build TypeScript/Vite. Non si sono effettuate inferenze reali, non è stato avviato Docker e non si è eseguito codice di un modello sull'host. `sandbox/runner.py` originale resta byte-identico in quanto fingerprintato; il comportamento corretto è fornito dal nuovo runtime attivo per CLI/API. Eventuali invocazioni dirette al vecchio modulo storico restano codice legacy fuori dal nuovo percorso runtime.

L'integrazione con Flash-Next/Strata e altri LLM veri e i 35 test P/D richiedenti un Docker autorizzato rimangono fuori dall'accettazione CPU. Il warning di deprecazione Starlette/`httpx` non è stato eliminato installando nuove dipendenze.

## Accettazione

Suite baseline precedente a queste correzioni: `546 passed, 8 skipped, 1 warning, 9668 subtests passed`, exit code 0 in 315.68 s.

La nuova suite completa, build frontend e verifica finale degli hash vanno registrate qui solo dopo il loro esito effettivo. Non considerare un test saltato come superato.

Prove focalizzate post-patch già verificate indipendentemente dal coordinamento:

- `tests/test_second_audit_runtime_provenance.py`, `tests/test_second_audit_scoring.py`, `tests/test_second_audit_storage_api.py`, `tests/test_second_audit_sandbox_runtime.py`, regressioni originali di audit e CAS: **92 passed, 1 warning** (5,90 s) in ambiente SQLite/CPU isolato.
- `tests/test_second_audit_sandbox_runtime.py`: **7 passed**, inclusi exit 124/152 simulati e timeout osservato dal watchdog dell'host.
- `frontend/tests/score-integrity.test.mjs`: **4 passed**, Node/React SSR; TypeScript PASS, Vite PASS (1580 moduli), bundle `frontend/dist/assets/index-QNUWXTb4.js`.
- Manifest mock prodotto dal nuovo builder: quattro chiavi SHA identiche al runtime API corrente; `runtime_provenance_attested=True`; autoconsistenza del comparatore True; politica `send_seed` diversa => confronto non comparabile.

Verificatore di sola lettura: `.validation/acceptance-recovery/audit-round2-20261122/verify_round2.py` (controlla i 13 file protetti, manifest e catalog, quattro fingerprint runtime, riepilogo pytest completo e asset frontend).

### Accettazione post-correzioni conclusiva

**Verdetto software: `PASS_NOEMA_SECOND_AUDIT_FROZEN_DATASET`**. La suite completa è stata eseguita nuovamente dopo le patch, con `NOEMA_HOME`, inference lock e directory temporanee esclusivi sotto `.validation/acceptance-recovery/audit-round2-20261122`:

```text
589 passed, 8 skipped, 1 warning, 9668 subtests passed in 314.31s (0:05:14)
ROUND2_FINAL_PYTEST_EXIT=0
ROUND2_VERIFIER_EXIT=0
```

Output integrale: `.validation/acceptance-recovery/audit-round2-20261122/pytest-full-final.log` (PowerShell 5.1, codifica UTF-16). Il verificatore ripetibile riconosce UTF-8/UTF-16 e ricontrolla byte per byte i 13 sorgenti protetti; **zero drift**. Manifest dataset 2.0, `catalog_hash(100)` e `source_hashes()` sono identici alla versione iniziale.

Fingerprint finale dei quattro componenti runtime attivi:

```text
scoring_runtime EE56BEDE33FABAE5F0D99150B23C3E3630755C69D20C9F670C5EF25E32DA54AA
runner_runtime  C2DE91BE1AB5C8F2CDEFE8F77A38EEF605D812143FFB75D0908E3122E35AF0C1
provider_openai 3E5B9C64F2260A68F0244AA754E35059A5A251D7BDC565E5B1162A17C1939FF7
sandbox_runtime C9429E6A3C9B845DFC717B71ADF59C93C6CBC3AB6DB650A937F4951ED7E36CD3
```

Validazione frontend finale: quattro test Node/React SSR PASS, TypeScript PASS, build Vite PASS, 1.580 moduli trasformati, bundle `frontend/dist/assets/index-QNUWXTb4.js`. Zero nuovi pacchetti installati.

Le porte 8000 (PID 31376) e 8765 (PID 10136) risultano in ascolto e non sono state toccate; 8893/8894 non in ascolto. Data/ora modifica del database di produzione invariata: 2026-11-19T06:19:21.5124535Z; lunghezza 2.076.672 byte. `pyproject.toml` invariato (SHA-256 `5612b1fc61a051e617158cc3e97b5ee2faafc3e04bfd4daa108afc7ce71640e7`). Workspace senza directory `.git`: nessun commit o push dichiarato.

Gli otto skip condizionali e l'unico warning di deprecazione Starlette restano espliciti, non vengono contati come PASS. L'accettazione non dimostra funzionamento su LLM reali o Docker attivo.
