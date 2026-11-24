# NOEMA-100 — Ricevuta di validazione, 18 novembre 2026

## Identità e ambito

- Workspace: `C:\Users\matte\Desktop\Saas\benchmark`
- Software: `0.1.0`; dataset attuale: `NOEMA-100 v1.1`.
- Manifest: `benchmark/manifest.json`.
- SHA-256 dataset, seed 100: `c7604930fb94d2cec09558ee4bb14f0d8a822fcb38e473c4a4ffa9ac5a3594b0`.
- Catalogo: 100 ID univoci, 20 R, 20 P, 15 D, 15 A, 15 L, 10 F, 5 I. 55 prove hanno versione per-caso 1.1, le altre 45 conservano 1.0; versione **complessiva** 1.1.
- Nessuna pubblicazione, nessuna inferenza GPU, nessun uso di modelli commerciali o servizi remoti. Le porte di sviluppo di altri processi sono rimaste inalterate.

## Esecuzione effettiva

| Verifica | Osservazione reale | Esito |
|---|---|---|
| Suite completa `python -m pytest -q` nel `.venv` | 157 test superati, 2044 subtest superati, 50,40 s; 1 warning non bloccante | PASS |
| Catalogo e manifest | 100/100 ID univoci; hash salvato = hash calcolato | PASS |
| Validazione CLI `noema validate --seed 100` | 100 catalogati, 65 riferimenti valutati, 35 `unsupported`, 0 `failures`, exit code **2/partial** | PARZIALE intenzionale |
| Sandbox P/D simulata | 35 unit test e 161 subtest; Docker-only, limiti CPU/RAM/processi, blocco rete, timeout, overflow, cancellazione, nessun fallback host | PASS CPU, non Docker reale |
| Oracle P20 | 6 seed × 20 prove × 10 casi = 1200 confronti con oracoli indipendenti | PASS su riferimenti attendibili |
| Oracle D15 | 6 seed × 15 prove × 26 casi = 2340 confronti con oracoli indipendenti, oltre a 35 edge case e 1500/1500 bug originali rilevati da input nascosti su 100 seed | PASS su riferimenti attendibili |
| Agentic A15 | 15000/15000 replay di riferimenti e piani native su 1000 seed; nessun punteggio per stato immutato/inspect-only | PASS CPU |
| Long context L15 | 210 documenti verificati da solver indipendente; 375000 casi strutturati su 25000 seed senza eccezioni; leak artificiali eliminati | PASS CPU |
| F/I reliability | 7500/7500 soluzioni di riferimento su 500 seed; 2500 risposte I ricostruite indipendentemente; mean Brier esposta separatamente | PASS CPU |
| Provider OpenAI-compatibile | 28 test HTTP/SSE localhost: tool native, JSON singolo/batch, retry, errori e timeout, ripetizioni, seed, SQLite, lock processi | PASS fixture HTTP |
| Frontend React | `typecheck` PASS, build Vite PASS (1580 moduli), 17/17 test browser Edge, 8 schermate, responsive 320/390/768, 0 errori JS/HTTP inattesi | PASS |
| Export | JSON, CSV, HTML autonomo e PDF emessi; test API redazione credenziali, CSV formula-escaping, manifest e report coerenti; PDF `%PDF-` verificato | PASS sintattico |
| Full-suite sintetica | Run `0e26fd0a-5d44-4eee-aea3-b66de6807f5f`: 100 risultati, 65 scored, 35 `unsupported`, 65% coverage, `capability_official=false` | PASS infrastruttura, non misura LLM |

L'esecuzione end-to-end sintetica e la validazione del catalogo sono archiviate **solo localmente** sotto `.validation/acceptance-v11-20261118/`. La cartella di produzione `data/` non è stata popolata con punteggi dimostrativi. Le evidenze browser sono in `frontend/.toolchain/test-data/e2e-report.json`, separate dal database dell'utente.

## Correzioni sostanziali rispetto a v1.0

1. D01 e D06: inseriti casi nascosti capaci di riconoscere bug prima non rilevati su alcuni seed; D ora gestisce timeout/cancellazione senza attribuire punteggi.
2. Agentic: prompt JSON iterativo allineato a runner, piani nativi e fallback testati su server HTTP simulato, scoring solo per nuovi stati raggiunti, timeout totale monotono per caso.
3. Long context: posizioni dei fatti non prevedibili, marcatori artificiali dei distractor eliminati, rispetto ordine liste e generatori robusti ai seed con collisioni.
4. Reliability: impedito credito eccessivo per stati incoerenti, rimosso F01 ambiguo, esposizione della calibrazione mean Brier per le prove valide.
5. Runner: classificazione distinta errore modello, timeout, non supportato; retry controllato; cancellazione durante lock e tool; comparabilità severa con differenze di engine/quantizzazione/hardware/context.
6. Report: report JSON/CSV/HTML/PDF comprensivi di configurazione, versione/hash, copertura, performance separate; protezioni contro divulgazione delle chiavi API e CSV formula injection.
7. Dashboard: Test Explorer ora recupera il prompt pubblico su richiesta, senza oracoli nascosti.

## Limiti non superati: NO-GO all'accettazione ufficiale

- **Docker reale:** CLI Docker/Podman non installate, WSL non disponibile, daemon/pipe/service assenti. **0/35 prove P/D eseguite in container reale**. I test di isolamento/timeout/cancellazione usano un emulatore CPU del comando Docker; non attestano un container reale. Non è stato eseguito codice generato da modelli sull'host.
- **LLM locale autorizzato:** nessun run reale eseguito su un endpoint LLM con ownership/autorizzazione GPU attestata. I test di protocollo usano un finto server OpenAI compatibile esclusivamente localhost e il mock interno. Quindi **nessun capability score ufficiale di un modello**.
- **Conteggio token del contesto lungo:** senza tokenizer del modello è disponibile soltanto la misura nominale/proxy; una verifica di contesto non può escludere ogni troncamento silenzioso. Le risposte di errore esplicito del provider per contesto insufficiente risultano `unsupported` e non vengono trasformate in 0.
- **Rapporto PDF visivo:** verificato formato e contenuto del PDF tramite generazione e test; la validazione visuale viene registrata separatamente se disponibile un renderer. Non attribuire un PASS visuale in assenza di osservazione.

## Riproduzione

Apri PowerShell nella cartella `C:\Users\matte\Desktop\Saas\benchmark`:

```powershell
.\scripts\install.ps1
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\noema.exe validate --seed 100
.\.venv\Scripts\noema.exe serve --host 127.0.0.1 --port 8765
```

Per abilitare la validazione **reale** P/D in futuro, installa e avvia Docker Desktop (o un daemon Docker compatibile) e precarica `python:3.12-alpine`. Dopo aver verificato il daemon, ripeti `noema validate` senza eseguire codice degli LLM direttamente sul sistema host. La sandbox resta disabilitata quando non può avviare un container isolato.

Per una prova effettiva su LLM locale, registra prima un endpoint OpenAI compatibile autorizzato e controlla che l'engine disponga di risorse libere; quindi avvia `noema run --model MODEL_UUID --suite full --repeats 3 --seed 100`. Il report ufficiale richiede il 100% delle ripetizioni con stato valutato, un modello reale e l'identità dataset/configurazione registrata nel manifest.
