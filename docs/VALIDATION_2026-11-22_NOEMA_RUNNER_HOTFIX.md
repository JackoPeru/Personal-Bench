# NOEMA-100 — hotfix runner, provider, resume e report

**Data di accettazione:** 22 novembre 2026  
**Workspace:** `C:\Users\matte\Desktop\Saas\benchmark`  
**Vincolo vincolante:** nessuna modifica ai prompt, agli oracoli, ai grader o al catalogo; nessuna ricalcolazione dei punteggi già salvati.

## Identità del dataset e compatibilità

Il catalogo attualmente montato è **Dataset 2.0**, SHA-256:

`084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3`

Il catalogo **1.2** resta conservato nell'archivio storico. Gli hash precedenti ai fix sono registrati in
`.validation/acceptance-recovery/fixes-20261122/frozen-hash-before.json`.

**Attenzione tecnica:** i fingerprint del catalogo includono gli SHA dei moduli storici
`backend/core/runner.py` e `backend/core/scoring.py`. Modificare direttamente questi
file romperebbe l'identità dei run salvati e la protezione contro dataset mutati.
Per questo:

- `backend/core/runner.py` e `backend/core/scoring.py` sono stati lasciati
  **identici byte per byte** alla release originale.
- Il runtime attivo di API/CLI si trova nei nuovi moduli
  `backend/core/runner_runtime.py` e `backend/core/scoring_runtime.py`.
- `backend/providers/openai.py`, `backend/api/app.py`, `backend/cli.py`,
  `backend/reporting.py` e il frontend contengono i fix di compatibilità.
- Nessun aggiornamento del manifest del dataset `benchmark/manifest.json`;
  i **nuovi parametri sono salvati nel manifest di ciascun run**, non nel catalogo.
- I campi nuovi sono facoltativi; le configurazioni storiche senza questi campi
  continuano a essere lette e confrontate usando i vecchi valori predefiniti.

## Fix P0 — Chiamate ai tool testuali

Durante un run con `tool_protocol=native`, se la risposta streaming non contiene
`tool_calls` native valide, il runner prova il campo `content` secondo i formati:

- `{"tool":"inspect_state","arguments":{}}`
- `[{"name":"inspect_state","arguments":{}}]`
- `<tool_call>...JSON...</tool_call>`
- `<function=inspect_state>...JSON arguments...</function>`

Solo tool presenti in `agentic.tool_definitions(case)` e argomenti oggetto JSON
sono ammessi. Nomi sconosciuti, input vuoti, JSON malformato, argomenti non
oggetto e funzioni non dichiarate **non vengono eseguiti**.

Il runner può continuare una sequenza che alterna veri `tool_calls` e risposte
testuali; nelle metriche salvate annota `tool_protocol` configurato,
`effective_tool_protocol` (`native`/`json`/`text`/`mixed`) e
`parsed_from_text`.

**Evidenza E2E:** test `tests/test_http_sse_text_tool_fallback.py`. Un endpoint
SSE **CPU locale deterministico**, che emette intenzionalmente JSON come testo
anche quando riceve native tools, ottiene **1,0** su A02, A04 e A06 tanto in
modalità native quanto JSON. Questo prova l'interoperabilità software, **non**
una nuova inferenza reale del modello Flash-Next.

## Fix P0 — Token, thinking e troncamento

- Ogni test usa `max_tokens = max(case.max_tokens, run.max_tokens)`.
- Il tempo consentito scala per `timeout_multiplier` (1–20) e può anche
  partire da un `timeout` per-run.
- `finish_reason=length` non è più automaticamente `provider_error`:
  una risposta completa e valutabile passa al grader; una risposta non
  valutabile viene registrata `truncated`, `score=null`, con motivo,
  lunghezza e raw redatto.
- In caso di errore provider vengono salvati `raw_content` e
  `last_sse_event`, redatti rispetto alla chiave API configurata, ciascuno
  con limite effettivo **4096 byte UTF-8**, anche con testi multibyte.
- Nessuna dipendenza nuova è stata installata.

## Fix P1 — Scoring e report

Il campo storico `capability_score` non è stato reinterpretato né modificato.
I report aggiungono `capability_score_supported`, basato sulle sole prove
valutate, e `evaluated`/`supported`. `unsupported` per Docker o per
contesto non equivale a zero: resta non valutato e mantiene `score=null`.

`coverage_reason` e `category_breakdown` espongono distintamente
`graded`, `wrong`, `truncated`, `timeout`, `unsupported`,
`context`, `format`, `provider_error` e `missing`.
I run incompleti sono **provisional / non comparabili ufficialmente** e
riportano i relativi motivi.

I report JSON, HTML, CSV e PDF espongono i nuovi dettagli di copertura,
il protocollo configurato e le impostazioni di sampling/thinking. Il report
HTML e le righe CSV mostrano anche il protocollo **effettivo** per risultato
e il flag `parsed_from_text`. I confronti fra run includono
`reasoning_effort`, `enable_thinking`, `tool_protocol`, sampling e
`timeout_multiplier`.

I test in `tests/test_coverage_reason_report.py` verificano che risultati e
manifest di formato storico restino leggibili e che il valore originale di
`capability_score` non cambi; i test non modificano il DB dell'utente.

## Fix P1 — Recupero da SIGKILL

La CLI accetta:

```powershell
noema run --resume <run_id>
```

Non è necessario specificare di nuovo il modello: viene usata la
configurazione congelata nel run originario. Il runtime acquisisce il lock
inferenziale condiviso, riconcilia gli orfani `running` e prosegue solo
le coppie `(test_id, repetition)` ancora mancanti.

In `tests/test_resume_sigkill_integration.py` è stato **ucciso davvero**
un processo Windows a metà di un run CPU `mock://local` da 300 risultati,
poi la CLI ha effettuato il resume. Risultato verificato:

- **300 record finali distinti** e **300 eventi `test_result`**;
- **195 graded + 105 unsupported** come previsto senza daemon Docker;
- ogni riga precedente al crash è rimasta byte-equivalente per punteggio,
  stato, risposta, details e metrics.

Questo test non esegue mai codice inviato da un LLM e usa esclusivamente
una directory `NOEMA_HOME` privata.

## Fix P2 — Configurazione modello e UI

La registrazione modello e i run supportano: `temperature`, `top_p`,
`top_k`, `min_p`, `reasoning_effort`
(`none`/`low`/`medium`/`high`), `enable_thinking`,
`tool_protocol`, budget minimo di output e `timeout_multiplier`.
I parametri vengono congelati nel manifest del run e inoltrati nel body
OpenAI-compatible quando specificati.

Il frontend è stato controllato con TypeScript e Vite, senza nuove
dipendenze. L'E2E Edge con API locale isolata è **5/5 PASS**: fingerprint
immutato, persistenza dei parametri, payload/manifest con budget e
timeout effettivi, pagina Results con score supportato e motivi,
zero richieste a indirizzi esterni e zero errori browser.

Evidenza:
`frontend/.toolchain/test-data/runner-fixes-20261122-ui-v4/ui-model-fixes-report.json`.

## Accettazione e file di prova

L'intera suite Python viene eseguita in una directory separata:
`.validation/acceptance-recovery/fixes-20261122/`.
Il sommario finale verificato viene conservato in
`pytest-full-final-v3.stdout.txt` e può essere riletto da:

**Esecuzione conclusiva sul codice congelato:** `pytest -q`
ha restituito **515 passed, 1 warning, 9.668 subtests passed,
0 failed**, exit code **0**. L'unico warning è una deprecazione
`StarletteDeprecationWarning` di TestClient/httpx, preesistente; non è
stato installato `httpx2` né alcuna nuova dipendenza.

La verifica complementare `verify_hotfix_readonly.py` ha restituito
`PASS_NOEMA_RUNTIME_FIXES_FROZEN_DATASET`, exit code **0**.
Il relativo output JSON si trova in
`.validation/acceptance-recovery/fixes-20261122/verify-hotfix-readonly-final-v3.json`
(SHA-256:
`d4d2bae44e3edb428f5db7160294e047f9c748a2bcd6c3ca65823297ad425554`).
Oltre ai nove file congelati dell'inventario, vengono verificati gli SHA
dei due moduli originali `runner.py` e `scoring.py` rispetto al
manifest del catalogo.

**Prove mirate incluse nella suite:**

- `tests/test_runner_text_fallback_budget.py` e
  `tests/test_provider_length_diagnostics.py`: **39/39 PASS**, inclusi
  limiti reali di 4096 byte UTF-8.
- `tests/test_http_sse_text_tool_fallback.py`: **1/1 PASS**,
  A02/A04/A06 tutti `score=1.0` in protocollo native testuale e JSON.
- `tests/test_resume_sigkill_integration.py`: **1/1 PASS**,
  kill di processo + resume su 300 record senza duplicati.
- `tests/test_coverage_reason_report.py`: **3/3 PASS**,
  leggibilità storico, stessa capacità originale, report
  JSON/HTML/CSV/PDF e motivi di mancata valutazione.
- Browser Edge, `runner-fixes-20261122-ui-v4`: **5/5 PASS**.
  È stato verificato separatamente anche il riavvio della UI sul run
  completato: **`100.0/100`, `1 / 1` valutato/supportato,
  `Completed`, ranking `Not comparable / provisional`**.
  Prova `ui-results-reload-check.json`.

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
.\.venv\Scripts\python.exe -B .validation\acceptance-recovery\fixes-20261122\verify_hotfix_readonly.py
```

Lo script verifica gli SHA-256 **dei nove file congelati**, il fingerprint
effettivo dei 100 casi, le prove Python, il SIGKILL e l'E2E UI; non apre
il database di produzione, non avvia Docker e non usa GPU.

### Limitazioni

- **Non sono state rieseguite le quattro inferenze LLM reali.** I risultati
  di Strata/Flash-Next e Heretic citati dall'utente sono la diagnosi
  iniziale, non nuove misurazioni prodotte da questa correzione.
- Senza virtualizzazione/Docker operativo, i **35 casi P/D rimangono
  `unsupported`** e non devono essere interpretati come punteggio zero.
- I vecchi run rimangono leggibili; le nuove impostazioni di sampling
  possono rendere due run non confrontabili, ma **non modificano i valori
  già persistiti**.
- I processi di test sono ospitati su porte temporanee 8893; i servizi
  originari su 8000/8765 e il database originario non sono stati toccati.
