# Protocollo NOEMA-100 Dataset v2.0 (hard)

## Catalogo e isolamento degli oracoli

Il catalogo contiene esattamente 100 casi: R01–R20 (20), P01–P20 (20), D01–D15 (15), A01–A15 (15), L01–L15 (15), F01–F10 (10), I01–I05 (5). Ogni categoria implementa `generate(seed)`, `reference(case)`, `grade(case,response)`. La versione globale **2.0** aumenta la difficoltà dopo la saturazione osservata sulla precedente 1.2, senza cambiare la cardinalità né i contratti di API. La versione specifica di ciascun caso cambia quando viene modificato il comportamento. Le versioni 1.0, 1.1 e 1.2 rimangono storiche, con i rispettivi manifest archiviati.

Ogni caso include ID stabile, titolo, difficoltà, versione, seed, prompt, token budget, timeout, criteri/metadati e oracoli privati. La serializzazione pubblica usa un elenco esplicito di chiavi ammesse. Le prove di programmazione e debugging includono esempi pubblici e test nascosti. Le simulazioni agentiche verificano lo stato finale.

I prompt sono sintetici e generati deterministicamente. La stessa versione sorgente e lo stesso seed producono lo stesso catalogo. L'hash SHA-256 include prompt e hash dei file Python con generatori, oracoli e grading; un'alterazione del valutatore cambia il fingerprint e blocca il riutilizzo del manifest. Se la logica dei test o dei punteggi cambia, aumentare la versione del dataset.

## Punteggi e copertura

Per ogni prova `t`, con ripetizioni valide `r`, calcolare `s_t = mean(score[t,r])`, con valori da 0 a 1. Il punteggio sul sottoinsieme valutato è `100 * mean(s_t)`. La **copertura** è `n_ripetizioni_valutate / n_ripetizioni_previste`.

La media sulle singole prove evita che ripetizioni aggiuntive su un solo test ne alterino il peso. I risultati di test mancanti non sono implicitamente zero. Una risposta errata o JSON non valido può ricevere zero e mantenere lo stato distinto. `unsupported`, `timeout`, `provider_error` e `benchmark_error` hanno punteggio nullo (`null`) e causano copertura incompleta.

La qualifica `capability_official=true` si applica solo a un run `completed`, con esattamente tutti i 100 ID previsti e tutte le ripetizioni valutate, senza risultati sintetici. Un run di 65 test o con Docker assente può avere una media parziale, mai un risultato ufficiale.

Gli score specialistici coprono proprietà diverse e non si aggiungono al Capability Score: Reliability = F+I; Coding = P+D; Agentic = A. Le metriche di performance sono misurate da un test separato.

## Ripetibilità e confronto

Un manifest per run registra snapshot modello, versione e hash dataset, seed, test IDs, ripetizioni, temperatura, limiti di token e timeout, protocollo agentico e fingerprint della configurazione modello. Il run ripreso utilizza il manifest originale. I campioni sono univoci per `(run_id,test_id,repetition)` in SQLite; i completamenti già registrati non vengono duplicati.

Due run sono direttamente comparabili solo se coincidono versione/hash dataset, ID previsti, seed, ripetizioni, temperatura, token budget, timeout e protocollo strumenti, insieme alle condizioni pertinenti di engine, quantizzazione, hardware e finestra di contesto. Le varianti con condizioni diverse restano consultabili e affiancabili, ma il confronto indica `comparable=false`. Il benchmark non equipara automaticamente il tool calling nativo al protocollo JSON.

## Timing e limiti di misura

TTFT = istante del primo testo/token di tool ricevuto via SSE meno inizio richiesta; misurato con clock monotono. `output_tps` usa token output / tempo dopo TTFT se TTFT è osservabile. `aggregate_output_tps` usa la somma dei token di tutte le richieste completate / durata dell'intero gruppo, con concorrenza 1/2/4/8. `requests_per_second` è numero richieste concluse / durata del gruppo.

Le misure di input/output token provenienti dal server sono etichettate `provider`. Senza contatori affidabili, le stime tramite byte del testo sono etichettate `estimated`; non si qualificano come misura esatta del tokenizer. Per L01-L15 il preflight usa il massimo tra la stima `ceil(UTF8_bytes/3)` e un margine prudenziale del 10% sul target nominale del generatore, sempre distinto dal conteggio effettivo del tokenizer. L'API che rifiuta esplicitamente una richiesta per superamento contesto comporta `unsupported` con copertura incompleta. In assenza del tokenizer reale non si può garantire il rilevamento di ogni troncamento silenzioso: non presentare le dimensioni nominali 8/16/32/64k come conteggi esatti. Le metriche interne di prefill non possono essere dedotte in modo esatto dal solo tempo al primo token.

## Validazione e limiti attuali

`noema validate` controlla cardinalità/ID, referenze, rifiuti negativi, sorgenti hash e stabilità. Le categorie P/D richiedono la sandbox Docker per il grading reale di codice modello. In assenza del runtime riporta `validation_status=partial`, 35 riferimenti `unsupported` e codice di uscita 2. I controlli di correttezza delle soluzioni di riferimento eseguiti dagli autori dei test sono separati dall'esecuzione di codice non attendibile.

Ogni rapporto di fine test registra lo status effettivamente osservato; non attribuire dati sintetici del mock ad alcun modello reale.
