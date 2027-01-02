# Confronto preliminare NOEMA-100 v5.4

La suite `frontier` seleziona 17 ID nelle sette categorie. Gli stessi ID sono disponibili per il confronto con le edizioni precedenti. Nel report DeepSeek V4.1 Flash della v5.1 tutti e 17 avevano punteggio pieno.

| ID | Prova nella v5.4 |
|---|---|
| R01–R05, R09–R11 | Esperimenti adattivi su programmi impliciti, quote di attivazione comuni e squadre sovrapposte. |
| P01–P04 | Abbinamenti non incrociati e percorsi con passaggio di custodia sotto modifiche e rollback. |
| D08 | Quorum che cambiano con la scadenza delle revisioni e rollback sotto ricusazione. |
| A03 | Politica sicura anche quando si inverte una lettura e un'altra manca. |
| L11 | Deleghe e alias in sei viste, con un tetto di approvazioni per ogni posto. |
| F05 | Identificazione da margini incompleti con più profili alternativi di audit. |
| I01 | Composizione dei lotti dei due turni comuni e tre rami con chiusura e prenotazioni condivise. |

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
python -m scripts.diagnose_run report-v54-frontier.json --baseline report-v51.json
```

Verifica che il modello registrato abbia lo stesso contesto e protocollo strumenti. Il confronto usa le coppie per ID e ripetizione con un voto su entrambi i lati. Segnala a parte la copertura e le differenze nei fingerprint del runtime. Se sul server il provider, lo scorer o la sandbox hanno modifiche locali, conserva la stessa versione di ciascuno per isolare l'effetto del dataset. Un troncamento resta un tentativo senza voto.

I risultati del sottoinsieme danno una prima misura del divario. Ripeti su un seed separato dopo aver fissato le specifiche. Per confermare l'obiettivo 40–45% serve una suite completa sullo stesso modello, con tutte le prove valutate.
