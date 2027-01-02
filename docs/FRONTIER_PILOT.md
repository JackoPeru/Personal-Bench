# Confronto preliminare NOEMA-100 v5.5

La suite `frontier` seleziona gli stessi 17 ID nelle sette categorie. Nel report DeepSeek V4.1 Flash della v5.1 tutti e 17 avevano punteggio pieno.

| ID | Prova nella v5.5 |
|---|---|
| R01–R05, R09–R11 | Reti di decisioni con conteggi e testimoni esatti, vincoli controfattuali e attivazioni condivise. |
| P01–P04 | Ottimizzazione e unranking in reti decisionali di lunghezza crescente. |
| D08 | Selezione ottima di gruppi di scritture atomiche con quorum e scadenze. |
| A03 | Certificazione di una politica che tollera due inversioni in gruppi diversi e una lettura mancante. |
| L11 | Allocazione congiunta di pratiche e capacità fra tutte le sei viste d'archivio. |
| F05 | Margini incompleti, audit sovrapposti e quota comune per il conteggio esatto delle tabelle. |
| I01 | Piani su sei turni con due rivelazioni successive e scelte condivise. |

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
python -m scripts.diagnose_run report-v55-frontier.json --baseline report-v51.json
```

Verifica che il modello registrato abbia lo stesso contesto e protocollo strumenti. Il confronto usa le coppie per ID e ripetizione con un voto su entrambi i lati. Segnala a parte la copertura e le differenze nei fingerprint del runtime. Se sul server il provider, lo scorer o la sandbox hanno modifiche locali, conserva la stessa versione di ciascuno per isolare l'effetto del dataset. Un troncamento resta un tentativo senza voto.

I risultati del sottoinsieme danno una prima misura del divario. Ripeti su un seed separato dopo aver fissato le specifiche. Per confermare l'obiettivo 40–45% serve una suite completa sullo stesso modello, con tutte le prove valutate.
