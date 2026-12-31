# Pilota NOEMA-100 v5.2

L'edizione `5.2-pilot2` comprende 17 prove in tutte e sette le categorie. Gli ID del pilota sono selezionabili con `--suite frontier`.

| ID | Prova |
|---|---|
| R01–R05, R09–R11 | Ricostruzione di programmi da esempi con un'osservazione corrotta, scelta dell'esperimento discriminante e progetto di rete con riparazioni dopo il guasto. |
| P01–P04 | Copertura esatta con interazioni tra scelte, sintesi e ordinamento di sequenze ottime sotto regole sovrapposte. |
| D08 | Correzione di un registro ramificato con fusioni, revoche e conflitti tra revisioni. |
| A03 | Certificazione di una politica diagnostica minimax ed esecuzione interattiva secondo le letture ottenute. |
| L11 | Riconciliazione del registro a due date con autorizzazioni e revisioni indipendenti, seguita dalla scelta di una riparazione comune. |
| F05 | Identificazione parziale di esiti controfattuali da soli dati marginali e vincoli tra coorti. |
| I01 | Regolamento simultaneo con riserve in scadenza, precedenze e limite sulla disponibilità nei conti. |

## Leggere il run precedente

```bash
python -m scripts.diagnose_run report-v51.json
```

L'audit ricava copertura, punteggi per categoria e intervallo dello score a copertura completa dalle righe del report. Ogni tentativo incompleto conserva il proprio stato. L'output include i motivi di chiusura e i token misurati quando presenti. Le risposte del modello e l'URL del provider restano nel report originale.

## Misurare il pilota

Usa lo stesso checkpoint, endpoint, impostazioni di generazione e seed del run precedente. Il selettore pilota usa i normali verificatori e la sandbox del runner. Per la configurazione DeepSeek Flash con profilo `max`, seed 100, 65.536 token, timeout di 3.600 secondi e compattazione attiva, usa questi parametri.

```bash
noema run --model MODEL_UUID --suite frontier --seed 100 --repeats 1 --max-tokens 65536 --timeout 3600 --temperature 0 --reasoning-effort max --auto-compact
noema report RUN_UUID --format json
python -m scripts.diagnose_run report-pilot.json --baseline report-v51.json
```

Verifica che il modello registrato abbia lo stesso contesto e protocollo strumenti. Il confronto usa le coppie per ID e ripetizione con un voto su entrambi i lati. Segnala a parte la copertura e le differenze nei fingerprint del runtime. Se sul server il provider, lo scorer o la sandbox hanno modifiche locali, conserva la stessa versione di ciascuno per isolare l'effetto del dataset. Un troncamento resta un tentativo senza voto.

I risultati del pilota guidano la scelta delle prossime prove. Ripeti su un seed separato dopo aver fissato le specifiche. Per confermare l'obiettivo 40–45% serve una suite completa sullo stesso modello, con tutte le prove valutate.
