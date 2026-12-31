# Pilota NOEMA-100 v5.2

Il pilota contiene otto prove di ragionamento e quattro di programmazione. R01–R04 ricostruiscono un programma da esempi con un'osservazione corrotta, poi scelgono la coppia di celle che distingue meglio le ipotesi rimaste. R05–R08 scelgono modifiche di rete prima di conoscere il guasto e ricalcolano i flussi in ogni scenario. P01–P02 richiedono coperture esatte con interazioni tra le scelte. P03–P04 sintetizzano e ordinano sequenze ottime con regole temporali sovrapposte.

## Leggere il run precedente

```bash
python -m scripts.diagnose_run report-v51.json
```

L'audit ricava copertura, punteggi per categoria e intervallo dello score a copertura completa dalle righe del report. Ogni tentativo incompleto conserva il proprio stato. L'output include i motivi di chiusura e i token misurati quando presenti. Le risposte del modello e l'URL del provider restano nel report originale.

## Misurare il pilota

Usa lo stesso checkpoint, endpoint, impostazioni di generazione e seed del run precedente. Il selettore pilota usa i normali verificatori e la sandbox del runner.

```bash
noema run --model MODEL_UUID --suite frontier --seed 100 --repeats 1
noema report RUN_UUID --format json
python -m scripts.diagnose_run report-pilot.json --baseline report-v51.json
```

Sostituisci seed, ripetizioni e override con i valori del manifest effettivo. Il confronto usa le coppie per ID e ripetizione con un voto su entrambi i lati. Riporta a parte il numero di coppie disponibili e i tentativi incompleti. I budget predefiniti possono variare per caso tra le edizioni. Per controllare questa variabile registra lo stesso override di generazione in un nuovo run di entrambe le versioni e verifica che sia almeno pari ai budget dei casi selezionati.

I risultati del pilota guidano la scelta delle prossime prove. Ripeti su un seed separato dopo aver fissato le specifiche. Per confermare l'obiettivo 40–45% serve una suite completa sullo stesso modello, con tutte le prove valutate.
