# NOEMA-100

**Private AI Intelligence & Performance Benchmark**. Applicazione locale per valutare e confrontare modelli LLM tramite 100 prove originali, verificatori deterministici, scenari agentici simulati e misurazioni delle prestazioni separate.

**NOEMA-100 v5.2-pilot2** è un checkout di calibrazione. La suite `frontier` seleziona 17 candidati in tutte e sette le categorie. Consente il confronto rispetto ai risultati v5.1 sugli stessi ID. [Protocollo del pilota](docs/FRONTIER_PILOT.md)

**NOEMA-100 v5.1** mantiene 100 prove nelle sette categorie. Riscrive le 20 prove di ragionamento e le 20 di programmazione con 15 famiglie di problemi. Le 15 prove di debugging usano gruppi di regressioni scelti per intercettare implementazioni parzialmente corrette.

Il **40–45%** è l'obiettivo empirico per i modelli che ottengono il 90–95% sulla v4. Il confronto richiede coppie di run dello stesso modello con copertura completa. `python -m scripts.calibrate --pair v4.json v51.json` controlla le condizioni dei report e calcola il divario complessivo e per categoria. [Protocollo di calibrazione](docs/BENCHMARK_PROTOCOL.md#calibrazione-v4-v51)

Le edizioni di riferimento sono la v4 al commit `6115424` e la v5.0 al commit `47c183d`. [Manifest v4.0](benchmark/manifests/noema-v4.0-seed100.json) · [Manifest v5.0](benchmark/manifests/noema-v5.0-seed100.json)

Il software mantiene versione `0.1.0`. La valutazione è locale. Un endpoint modello remoto, se configurato, può ricevere i prompt del benchmark.

## Avvio su Windows (PowerShell)

Apri PowerShell nella cartella `C:\Users\matte\Desktop\Saas\benchmark`.

```powershell
Set-Location 'C:\Users\matte\Desktop\Saas\benchmark'
.\scripts\install.ps1
.\.venv\Scripts\noema.exe serve --host 127.0.0.1 --port 8893
```

La dashboard è disponibile su **http://127.0.0.1:8893** e la documentazione REST su **http://127.0.0.1:8893/docs**. Il server si avvia solo su localhost. La porta 8893 è un esempio: scegli un'altra porta libera se già in uso. Non avviare una seconda istanza sulla porta 8765 se occupata da altri servizi.

L'installer crea un ambiente virtuale `.venv` dentro il progetto e installa tutte le dipendenze Python al suo interno, senza modificare quelle degli altri progetti. La compilazione frontend è già presente nella cartella `frontend/dist`.

Se PowerShell blocca lo script, esegui i comandi equivalenti dal progetto:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m pip install -e ".[hardware,pdf]"
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli serve --host 127.0.0.1 --port 8765
```

Il frontend è React/TypeScript e può essere compilato una sola volta durante l'installazione con `npm install` e `npm run build` dentro `frontend`. Dopo la compilazione, il server Python distribuisce i file statici e non richiede Node per l'esecuzione. Se `frontend/dist` è assente, rimane disponibile l'API ma non la dashboard.

## Configura un modello locale

Apri **Models** nella dashboard. Inserisci il nome, l'endpoint compatibile con OpenAI, l'identificativo modello del server, la finestra di contesto, la quantizzazione e l'engine. Imposta il protocollo degli strumenti su `native` oppure `json`.

Esempio per TabbyAPI, llama.cpp o altro server compatibile su porta 5000:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli models --add --name "LLM locale" --provider-model "MODEL_ID_DEL_SERVER" --base-url "http://127.0.0.1:5000/v1" --engine "TabbyAPI" --context-window 131072 --quantization "EXL3"
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli models
```

Il campo `--provider-model` deve contenere l'ID realmente accettato dal server. Puoi usare `/api/models/discover?base_url=...` o la funzione di ricerca modelli per leggere l'elenco del provider.

## Esegui il benchmark

Sostituisci `MODEL_UUID` con l'ID del modello configurato.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli validate
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli list
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli run --model MODEL_UUID --suite reasoning
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli run --model MODEL_UUID --suite full --repeats 3 --seed 100 --temperature 0
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m backend.cli performance --model MODEL_UUID
```

**Compattazione automatica attiva di default.** Se la generazione raggiunge il limite di token con una risposta incompleta, NOEMA può chiedere allo stesso modello di riassumere i progressi disponibili e riprendere la prova dal prompt originale. Nelle prove agentiche può anche ridurre la cronologia prima che si esaurisca lo spazio. Sono consentite fino a due compattazioni per prova e ripetizione, entro il tempo assegnato. Le chiamate aggiuntive consumano token. Il report ne indica il costo in token e secondi.

Puoi disattivarla nella dashboard, aggiungendo `--no-auto-compact` al comando `run` oppure inviando `"auto_compact": false` all'API. Il prompt iniziale deve comunque entrare nella finestra del modello. Se il server non restituisce alcun progresso, NOEMA non può recuperare il ragionamento interno. Consulta il [protocollo](docs/BENCHMARK_PROTOCOL.md#compattazione-automatica) per i criteri di confronto.

Il runner salva ogni risposta durante l'esecuzione. La dashboard permette di annullare e riprendere i run senza ripetere gli ID e le ripetizioni già salvati. Una coda seriale e un lock tra processi NOEMA della stessa installazione evitano benchmark simultanei sulla stessa GPU. La suite separata `performance` misura livelli di concorrenza 1, 2, 4 e 8.

Per ripetere l'intera suite automatizzata in un ambiente virtuale del progetto:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[hardware,pdf,dev]'
.\.venv\Scripts\python.exe -m pytest -q
```

Quando il motore Docker non è disponibile, `noema validate` restituisce codice di uscita **2** (`partial`): per P/D il punteggio è `null`, il provider non viene interpellato per quei test e il sistema non esegue codice generato dal modello sull'host Windows. La copia del software installato non rende automaticamente operativo il daemon Linux: servono WSL2, virtualizzazione AMD SVM abilitata e immagine Docker in cache.

I report JSON, CSV e HTML si salvano in `reports/`. Esporta anche PDF da `/api/reports/<RUN_UUID>?format=pdf`. La persistenza SQLite è in `data/noema.sqlite3`. Puoi impostare una cartella alternativa con `--results-dir` nei comandi CLI.

## Sicurezza delle prove di codice

Le 20 prove **P01–P20** e i 15 scenari **D01–D15** eseguono codice generato dal modello solo in container Docker isolati. La sandbox richiede Docker funzionante e l'immagine attendibile `python:3.12-alpine` già presente localmente. L'immagine deve essere scaricata durante la preparazione; il runner usa `--pull=never` e disabilita la rete del container.

```powershell
docker pull python:3.12-alpine
docker image inspect python:3.12-alpine
```

Se Docker non è disponibile, queste 35 prove risultano **non supportate** e non ricevono uno zero inventato. Non viene usato alcun fallback che esegua codice non attendibile su Windows. Le altre 65 prove funzionano senza Docker.

## Interpretazione dei risultati

Ogni prova produce un valore nell'intervallo 0–1. Il **Capability Score** è la media per test, moltiplicata per 100. Le ripetizioni vengono prima aggregate per prova. La copertura indica la frazione di esecuzioni con valutazione effettiva; la classifica ufficiale richiede tutti e 100 i test valutati.

I valori **Reliability**, **Coding**, **Agentic** e le **Performance** sono viste separate: non vengono sommati una seconda volta al punteggio generale. Le condizioni di comparabilità includono hash del dataset, seed, temperatura, token budget, timeout, ripetizioni e protocollo strumenti. Un modello fittizio è indicato come **synthetic**: serve per i test software e non costituisce un benchmark reale.

Il TTFT è rilevato con timestamp monotoni su SSE. I token indicati dal server hanno fonte `provider`; in loro assenza si usa una stima dichiarata. La durata di prefill interna al server rimane non disponibile quando l'API non la espone. RAM/VRAM rilevate da NVML si riferiscono alla macchina che esegue NOEMA, e la VRAM globale può includere processi esterni.

## Organizzazione

`backend/` comprende REST, runner, storage, adapter OpenAI, grading, scoring e metriche. `benchmark/` contiene le 7 categorie e gli oracoli locali. `sandbox/` contiene il runner Docker. `frontend/` contiene React, TypeScript e la UI. `tests/` include test unitari e end-to-end CPU. `docs/` descrive protocollo e sicurezza.

Per la metodologia e i criteri di confronto, consulta [BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md). Per i limiti di isolamento, consulta [SECURITY.md](docs/SECURITY.md).

La validazione tecnica del 18 novembre 2026 e gli impedimenti residui sono documentati in [VALIDATION_2026-11-18.md](docs/VALIDATION_2026-11-18.md).

La ricevuta della release **v1.2** (inclusi 342 test Python PASS, clean install, browser Edge e run mock) è storica: [VALIDATION_2026-11-18_NOEMA100_FINAL_DA448ACB.md](docs/VALIDATION_2026-11-18_NOEMA100_FINAL_DA448ACB.md).
