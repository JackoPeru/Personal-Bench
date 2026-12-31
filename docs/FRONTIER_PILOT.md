# Confronto preliminare NOEMA-100 v5.2

La suite `frontier` seleziona 17 prove della v5.2 in tutte le sette categorie. Sono gli ID valutati con punteggio pieno nel report DeepSeek V4.1 Flash della v5.1 e già usati nella selezione `5.2-pilot2`.

| ID | Prova nella v5.2 |
|---|---|
| R01–R05, R09–R11 | Induzione da esempi con osservazioni corrotte, progetto di rete e sostituzione di componenti dopo guasti correlati. |
| P01–P04 | Copertura esatta con interazioni tra scelte, sintesi e ordinamento di sequenze ottime sotto regole sovrapposte. |
| D08 | Fusioni tra registri ramificati con conflitti, revoche e aggiornamenti condizionati ai valori di dominio. |
| A03 | Certificazione di una politica minimax a costo e risorse variabili, con lettura interattiva e chiusura del registro. |
| L11 | Ricostruzione dell'archivio a tre date, seguita dalla scelta congiunta di una riparazione comune e tre riserve. |
| F05 | Conteggio e identificazione parziale da margini e vincoli anche non lineari, prima e dopo la sostituzione di un audit. |
| I01 | Regolamento simultaneo con liquidità riciclabile e riesecuzione controfattuale dal medesimo stato. |

## Leggere il run precedente

```bash
python -m scripts.diagnose_run report-v51.json
```

L'audit ricava copertura, punteggi per categoria e intervallo dello score a copertura completa dalle righe del report. Ogni tentativo incompleto conserva il proprio stato. L'output include i motivi di chiusura e i token misurati quando presenti. Le risposte del modello e l'URL del provider restano nel report originale.

## Misurare il sottoinsieme

Usa lo stesso checkpoint, endpoint, impostazioni di generazione e seed del run precedente. Il selettore pilota usa i normali verificatori e la sandbox del runner. Per la configurazione DeepSeek Flash con profilo `max`, seed 100, 65.536 token, timeout di 3.600 secondi e compattazione attiva, usa questi parametri.

```bash
noema run --model MODEL_UUID --suite frontier --seed 100 --repeats 1 --max-tokens 65536 --timeout 3600 --temperature 0 --reasoning-effort max --auto-compact
noema report RUN_UUID --format json
python -m scripts.diagnose_run report-pilot.json --baseline report-v51.json
```

Verifica che il modello registrato abbia lo stesso contesto e protocollo strumenti. Il confronto usa le coppie per ID e ripetizione con un voto su entrambi i lati. Segnala a parte la copertura e le differenze nei fingerprint del runtime. Se sul server il provider, lo scorer o la sandbox hanno modifiche locali, conserva la stessa versione di ciascuno per isolare l'effetto del dataset. Un troncamento resta un tentativo senza voto.

I risultati del sottoinsieme danno una prima misura del divario. Ripeti su un seed separato dopo aver fissato le specifiche. Per confermare l'obiettivo 40–45% serve una suite completa sullo stesso modello, con tutte le prove valutate.
