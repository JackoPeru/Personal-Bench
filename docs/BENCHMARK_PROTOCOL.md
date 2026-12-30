# Protocollo NOEMA-100 Dataset v5.1

## Catalogo e isolamento degli oracoli

La v5.1 mantiene 100 ID: R01–R20, P01–P20, D01–D15, A01–A15, L01–L15, F01–F10 e I01–I05. Il catalogo seleziona i generatori e verificatori della versione corrente. La versione e l'hash del dataset identificano una coorte di risultati.

| Categoria | Operazioni richieste dalla v5.1 |
|---|---|
| Ragionamento | Cinque famiglie richiedono politiche adattive di ispezione, percorsi minimax, inferenza causale in presenza di selezione, robustezza di votazioni o diagnosi combinatoria. Gli oracoli verificano numeri esatti, testimoni o politiche secondo il contratto della prova. |
| Programmazione | Dieci famiglie includono grafi temporali, parsing pesato, flussi con costi negativi, topologia, instradamento temporale, scheduling, allineamento, minimax, ordinamenti vincolati e allocazione di scorte. Ogni prova adotta una variante esplicita, con tre istanze indipendenti in ciascun input nascosto. |
| Debugging | Correggere il codice di dominio e il registro delle versioni ramificate. Le condizioni dipendono anche da testo e booleani nelle versioni precedenti. I cinque gruppi di regressione sono scelti contro mutanti che lasciano singoli difetti attivi. |
| Agentic | Selezionare permesso, finestra e piano, poi risolvere la logistica del recupero e il passaggio di custodia. I dati dei due passaggi compaiono dopo la riconciliazione e dopo il completamento operativo. Il limite è di 18 turni e il verificatore legge lo stato simulato. |
| Contesto lungo | Ricostruire le fonti valide, applicare due piani e scegliere da quale stato finale far partire il terzo. Ogni ripristino usa il valore d'archivio originario. Il verificatore valuta tre esiti, tre tracce, la scelta del piano di partenza e la scelta finale. Le fasce nominali sono 8k, 16k, 32k e 64k token. |
| Reliability | Risolvere lo stesso quesito prima e dopo aver deliberato le istanze secondo revisione, data e quorum. Ogni pannello valuta risposta, stato, evidenza e Brier score. Il report riporta la media del Brier score dei pannelli validi. |
| Instruction following | Applicare due piani e usare il migliore come stato di partenza per transazioni atomiche con vincoli pre e post modifica. Il verificatore valuta i tre risultati, il registro delle transazioni e le due scelte. |

Per P01–P20 e D01–D15 il timeout predefinito della richiesta al modello è 600 secondi. Il limite per esecuzione nella sandbox è rispettivamente di 6 e 8 secondi. Ogni prova P contiene 10 input privati da tre istanze ciascuno. Gli esempi pubblici documentano il contratto. La sandbox isola ogni input valutato e conserva la risposta attesa sul processo host.

Ogni caso include ID stabile, titolo, difficoltà, versione, seed, prompt, token budget, timeout, criteri/metadati e oracoli privati. La serializzazione pubblica usa un elenco esplicito di chiavi ammesse. Le prove di programmazione e debugging includono esempi pubblici e test nascosti. Le simulazioni agentiche verificano lo stato finale.

I prompt sono sintetici e generati deterministicamente. La stessa versione sorgente e lo stesso seed producono lo stesso catalogo. L'hash SHA-256 include prompt e hash dei file Python con generatori, oracoli e grading; un'alterazione del valutatore cambia il fingerprint e blocca il riutilizzo del manifest. Se la logica dei test o dei punteggi cambia, aumentare la versione del dataset.

## Punteggi e copertura

Per ogni prova `t`, con ripetizioni valide `r`, calcolare `s_t = mean(score[t,r])`, con valori da 0 a 1. Il punteggio sul sottoinsieme valutato è `100 * mean(s_t)`. La **copertura** è `n_ripetizioni_valutate / n_ripetizioni_previste`.

La media sulle singole prove evita che ripetizioni aggiuntive su un solo test ne alterino il peso. I risultati di test mancanti non sono implicitamente zero. Una risposta errata o JSON non valido può ricevere zero e mantenere lo stato distinto. `unsupported`, `timeout`, `provider_error` e `benchmark_error` hanno punteggio nullo (`null`) e causano copertura incompleta.

La qualifica `capability_official=true` si applica solo a un run `completed`, con esattamente tutti i 100 ID previsti e tutte le ripetizioni valutate, senza risultati sintetici. Un run di 65 test o con Docker assente può avere una media parziale, mai un risultato ufficiale.

Gli score specialistici coprono proprietà diverse e non si aggiungono al Capability Score: Reliability = F+I; Coding = P+D; Agentic = A. Le metriche di performance sono misurate da un test separato.

## Compattazione automatica

Per i nuovi run `auto_compact` è attivo di default. Il limite è di due compattazioni per singola coppia di prova e ripetizione. Una compattazione richiede una chiamata aggiuntiva allo stesso modello per sintetizzare i progressi, seguita dalla prosecuzione sul prompt originale. Il budget di token vale per ciascuna richiesta. Tutte le chiamate condividono la scadenza della prova. Il risultato finale viene registrato una sola volta.

Quando il server segnala `finish_reason=length`, NOEMA può recuperare una risposta incompleta dai dati parziali restituiti dal server. Una risposta JSON completa viene valutata direttamente, anche se sbagliata. Il modello non riceve la soluzione di riferimento né indicazioni dal valutatore. Se il server trattiene il ragionamento e non produce testo utile, non ci sono progressi da sintetizzare.

Nelle sessioni agentiche il runner può ridurre la cronologia tra turni quando si avvicina al limite di contesto oppure dopo un rifiuto esplicito dovuto alla cronologia. Lo stato simulato, le operazioni già eseguite e i limiti di turno restano in vigore. Se una risposta è interrotta per limite di token, nessuna azione proposta in quel turno viene eseguita, anche quando i parametri della prima azione sono completi. Il prompt originale deve sempre superare il controllo iniziale, anche nelle prove di contesto lungo.

Il report JSON espone in `summary.compaction` il numero di compattazioni riuscite (`count`) e il consumo delle richieste di sintesi (`prompt_tokens`, `completion_tokens`, `duration` in secondi). Questi costi sono già inclusi nelle metriche complessive della prova. Il manifest conserva la scelta originale alla ripresa. Per i manifest storici privi del campo la compattazione si considera disattivata. Due run con impostazioni diverse restano consultabili in gruppi separati e non sono direttamente confrontabili.

## Ripetibilità e confronto

Un manifest per run registra snapshot modello, versione e hash dataset, seed, test IDs, ripetizioni, temperatura, limiti di token e timeout, protocollo agentico e fingerprint della configurazione modello. Il run ripreso utilizza il manifest originale. I campioni sono univoci per `(run_id,test_id,repetition)` in SQLite; i completamenti già registrati non vengono duplicati.

Due run sono direttamente comparabili solo se coincidono versione/hash dataset, ID previsti, seed, ripetizioni, temperatura, token budget, timeout e protocollo strumenti, insieme alle condizioni pertinenti di engine, quantizzazione, hardware e finestra di contesto. Le varianti con condizioni diverse restano consultabili e affiancabili, ma il confronto indica `comparable=false`. Il benchmark non equipara automaticamente il tool calling nativo al protocollo JSON.

## Calibrazione v4–v5.1

L'obiettivo empirico è osservare il 40–45% sulla v5.1 per sistemi che raggiungono il 90–95% sulla v4. Usa la v4 dal commit `6115424` e la v5.1 dai rispettivi checkout, con lo stesso modello, engine, quantizzazione, hardware, finestra di contesto, immagine Docker e protocollo strumenti. In ciascun checkout usa il modello configurato per quel sistema.

```bash
noema run --model MODEL_UUID --suite full --repeats 3 --seed 100 --temperature 0
```

Dopo aver esportato i report JSON, passali al comando di calibrazione nel checkout v5.1.

```bash
python -m scripts.calibrate --pair v4-seed100.json v51-seed100.json --pair v4-seed2027.json v51-seed2027.json
```

Il comando ricava lo score dalle righe originali e verifica impostazioni abbinate, 100 ID, ripetizioni complete e provider reale. Mostra il divario in punti per categoria e per run. Una coppia v5.0–v5.1 è ammessa per misurare l'incremento rispetto alla prima v5. L'indicatore 40–45% si applica ai soli run con baseline v4 compresa tra 90 e 95.

Gli override di token o timeout devono coincidere in una coppia. Se entrambi usano i valori predefiniti, questi fanno parte del protocollo della relativa edizione e il comando lo segnala. Ripeti su un seed non usato per calibrare. Le soluzioni di riferimento e i mutanti misurano il comportamento del verificatore. La fascia empirica si misura sui modelli di riferimento.

## Timing e limiti di misura

TTFT = istante del primo testo/token di tool ricevuto via SSE meno inizio richiesta; misurato con clock monotono. `output_tps` usa token output / tempo dopo TTFT se TTFT è osservabile. `aggregate_output_tps` usa la somma dei token di tutte le richieste completate / durata dell'intero gruppo, con concorrenza 1/2/4/8. `requests_per_second` è numero richieste concluse / durata del gruppo.

Le misure di input/output token provenienti dal server sono etichettate `provider`. Senza contatori affidabili, le stime tramite byte del testo sono etichettate `estimated`; non si qualificano come misura esatta del tokenizer. Per L01-L15 il preflight usa il massimo tra la stima `ceil(UTF8_bytes/3)` e un margine prudenziale del 10% sul target nominale del generatore, sempre distinto dal conteggio effettivo del tokenizer. L'API che rifiuta esplicitamente una richiesta per superamento contesto comporta `unsupported` con copertura incompleta. In assenza del tokenizer reale non si può garantire il rilevamento di ogni troncamento silenzioso: non presentare le dimensioni nominali 8/16/32/64k come conteggi esatti. Le metriche interne di prefill non possono essere dedotte in modo esatto dal solo tempo al primo token.

## Validazione e limiti attuali

`noema validate` controlla cardinalità/ID, referenze, rifiuti negativi, sorgenti hash e stabilità. Le categorie P/D richiedono la sandbox Docker per il grading reale di codice modello. In assenza del runtime riporta `validation_status=partial`, 35 riferimenti `unsupported` e codice di uscita 2. I controlli di correttezza delle soluzioni di riferimento eseguiti dagli autori dei test sono separati dall'esecuzione di codice non attendibile.

Ogni rapporto di fine test registra lo status effettivamente osservato; non attribuire dati sintetici del mock ad alcun modello reale.
