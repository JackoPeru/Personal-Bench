# NOEMA-100 — correzione audit dei 10 rilievi

**Data:** 22 novembre 2026  
**Workspace:** `C:\Users\matte\Desktop\Saas\benchmark`  
**Base:** dataset 2.0, catalog fingerprint `084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3`.

## Perimetro

Corrette le anomalie rilevate in `.validation/acceptance-recovery/audit-20261122-total/AUDIT_REPORT.md`, senza modificare `benchmark/manifest.json`, i generatori di test, i grader, i moduli originali fingerprintati o i risultati SQLite già persistiti.

## Implementazioni

| Rilievo | Intervento | Moduli |
| --- | --- | --- |
| A01 | Redigere l'intera risposta HTTP/SSE prima di qualsiasi taglio diagnostico (500/4096 byte) per non persistere frammenti di chiavi. | `backend/providers/openai.py` |
| A02 | Identificare in ogni **nuovo manifest di run** gli SHA-256 dei runtime effettivi; comparatore rifiuta implicitamente la comparabilità tra run con provenienza assente o diversa. | `backend/core/runner_runtime.py`, `backend/core/scoring_runtime.py`, `backend/reporting.py` |
| A03 | Classifica a coorti omogenee per dataset/runtime/parametri; l'overview principale espone solo coorte corrente verificata, mantenendo i risultati storici consultabili. | `backend/api/app.py` |
| A04 | Includere lo status `invalid` (score 0) tra le prove valutate dello score supported-only; preservare `capability_score` storico. | `backend/core/scoring_runtime.py` |
| A05 | Considerare `reasoning_content` come primo output ai fini del TTFT e non generare TPS fittizi con finestra decode non positiva. | `backend/providers/openai.py` |
| A06 | Rispondere ad ogni `tool_call` native annunciata anche quando il budget impedisce ulteriori operazioni; preservare cronologia OpenAI valida. | `backend/core/runner_runtime.py` |
| A07 | Gestire argomenti `function.arguments` SSE ripetuti come snapshot senza concatenare JSON duplicati; supportare ancora delta incrementali. | `backend/providers/openai.py` |
| A08 | Riconciliazione atomica degli orfani con priorità alla cancellazione persistita ed evento SSE terminale unico. | `backend/storage/db.py` |
| A09 | Unificare la classificazione CLI con report/API usando `summarize_run`, incluso il controllo di stato terminale. | `backend/cli.py` |
| A10 | Limitare il numero di livelli di concorrenza (1–8 distinti, ciascuno 1–32) prima di creare richieste provider, anche in chiamata diretta al benchmark prestazionale. | `backend/api/app.py`, `backend/metrics/performance.py` |

## Compatibilità storica

- `capability_score` continua a seguire la semantica originale. La correzione riguarda il nuovo campo `capability_score_supported` calcolato al momento della consultazione/esportazione.
- I manifest dei run storici restano immutati. L'assenza di `runtime_source_sha256` viene segnalata come `unknown_runtime`, non sostituita retroattivamente con un hash inventato.
- `ranking_comparable` è un requisito di provenienza/eligibilità per una coorte, non una certificazione che qualsiasi coppia di modelli sia equivalente.
- Le differenze nell'identità del modello non bloccano di per sé il confronto cross-model; rimangono vincoli sul dataset, sul codice runtime e sulle impostazioni di valutazione.
- L'assenza di Docker mantiene `unsupported` e score nullo per i casi non eseguibili, senza trasformarli in zero.

## Prove nuove

- `tests/test_audit_provider_runtime_fixes.py`: credenziali ai confini di clipping HTTP/SSE, reasoning TTFT, snapshot SSE, tool batch oltre budget e runtime hash.
- `tests/test_audit_scoring_fixes.py`: invalid=0, media per test, comparabilità con/senza SHA, CLI vs API/report, esportazioni PDF/HTML/CSV/JSON.
- `tests/test_audit_store_api_fixes.py`: recupero atomico, eventi SSE e rollback, limiti API/performance, ranking tra dataset/runtime/configurazioni e modelli diversi.
- `tests/test_coverage_reason_report.py`: aspettative obsolete aggiornate per le nuove metriche, senza perdere gli assert del capability storico.

I test sono eseguiti con `NOEMA_HOME` e `NOEMA_INFERENCE_LOCK` privati sotto `.validation/acceptance-recovery/audit-fixes-20261122`.

## Limiti di accettazione

Questa lavorazione non esegue i quattro LLM reali, non usa la GPU, non avvia Docker e non modifica i servizi sulle porte 8000 e 8765. La compatibilità dei provider reali deve essere misurata con nuovi run controllati. Eventuali test saltati in assenza di tokenizer o dipendenze opzionali vanno dichiarati esplicitamente, senza considerarli superati.

## Accettazione conclusiva

**Esito finale: `PASS_AUDIT_FIXES_FROZEN_DATASET`, exit code 0.**

Suite completa rieseguita dopo tutte le patch e l'aggiornamento dell'asserzione legacy non più corretta:

```text
546 passed, 8 skipped, 1 warning, 9668 subtests passed in 311.03s (0:05:11)
FINAL_PYTEST_EXIT=0
```

Log nuovo, non una rilettura del preesistente:
`.validation/acceptance-recovery/audit-fixes-20261122/pytest-full-final.log`.

Il fallimento registrato nella prima suite post-patch era in
`tests/test_official_requires_terminal.py::test_completed_full_score_can_be_official_without_changing_scoring`: il test storico costruiva una fixture artefatta v1.2, senza hash del runtime, e richiedeva la sua inclusione nella classifica corrente. La nuova regola esclude giustamente questa fixture dal ranking, mantenendola consultabile in `ranking_cohorts`. L'asserzione è stata aggiornata senza modificare punteggi o grader. Test focalizzati dopo correzione: **40 passed**.

Frontend: TypeScript PASS, Vite PASS, 1580 moduli trasformati, bundle
`frontend/dist/assets/index-BA1tOK0d.js`.

Il verificatore ripetibile, in sola lettura, è:

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
.\.venv\Scripts\python.exe -B .validation\acceptance-recovery\audit-fixes-20261122\verify_audit_fixes.py
```

Verifiche finali: **13 file sorgente congelati identici**, `catalog_hash(100)` identico, manifest dataset 2.0 identico, `source_hashes()` identico, `pyproject.toml` identico (SHA-256 `5612b1fc61a051e617158cc3e97b5ee2faafc3e04bfd4daa108afc7ce71640e7`). Il database produzione `data/noema.sqlite3` conserva la modifica UTC `2026-11-19T06:19:21.5124535Z`. Porte 8000 (PID 31376) e 8765 (PID 10136) intatte; 8893/8894 non in ascolto. Il workspace continua a non avere `.git`: nessun commit è stato creato.

Gli **8 test saltati** non sono verifiche superate e il singolo warning
`StarletteDeprecationWarning` resta non bloccante. Non sono state installate nuove dipendenze. I nuovi test sono CPU e simulazioni deterministiche: non costituiscono prova di funzionamento sui modelli/provider reali e non rendono disponibili i 35 casi P/D senza Docker.
