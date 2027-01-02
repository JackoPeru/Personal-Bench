# Changelog

## Dataset v5.5

- Rafforzate le 100 prove con reti decisionali fino a 72 scelte, vincoli fra mondi e conteggi esatti.
- Aggiunte cinque famiglie eseguibili con istanze a scala crescente e verifica di valori, conteggi e testimoni.
- Esteso il confronto dei report completi e `frontier` alla v5.5.

## Dataset v5.4

- Rafforzate le 100 prove con quote condivise fra scenari, due forme indipendenti di errore di osservazione, scadenze delle revisioni e profili di audit alternativi.
- Aggiunte due famiglie eseguibili su abbinamenti non incrociati e percorsi con cambio di custodia.
- Estesi i confronti completi e `frontier` per confrontare la v5.4 con le edizioni precedenti.

## Dataset v5.3

- Rafforzate le 100 prove con scelte adattive dopo informazioni incomplete, dipendenze tra versioni, quorum soggetti a rollback e piani condivisi tra più scenari.
- Aggiornati i confronti di calibrazione per usare la v5.3 con le baseline precedenti.

## Dataset v5.2

- Rinnovate tutte le 100 prove. I nuovi contratti includono ricorso sotto vincoli, stato ramificato, certificazioni di politiche, prove d'archivio a tre date e audit non lineari.
- Aggiunta la selezione `frontier` per confrontare 17 ID in tutte le categorie con la v5.1. Il comando di calibrazione accetta anche confronti completi v5.1–v5.2.
- Aggiunto il profilo `reasoning_effort=max` alla CLI, all'API e alla dashboard.

## Dataset v5.1

- Scritti 40 nuovi problemi di ragionamento e programmazione con 15 famiglie di algoritmi e decisioni.
- Aggiunta copertura differenziale alle 15 prove di debugging. Le condizioni dei registri includono segnali da testo, numeri e booleani.
- Aggiunto un comando di calibrazione offline su coppie di report reali con copertura completa.

## Dataset v5.0

- Composizione con decisioni condizionali in tutte le sette categorie e nuovi verificatori deterministici per gli stessi 100 ID.
- Portafogli con recupero sotto vincoli, debugging di registri ramificati e fasi agentiche di recupero e custodia. Ricorsi, diramazioni e transazioni atomiche cambiano le evidenze e lo stato delle prove testuali.
- La sandbox rende leggibili al processo isolato i due file di esecuzione anche con umask restrittiva.
- Il protocollo descrive come misurare sui modelli reali il target del 40–45%.

## Dataset v2.0 (2026-11-18) — revisione difficoltà HARD

- Revisione sostanziale di tutti i 100 test dopo la saturazione osservata sui 65 eseguibili senza Docker: ragionamento combinatorio e composizionale, coding con specifiche e hidden più avversari, debugging multi-difetto, agentic stato/operazioni dipendenti, long context con prova incrociata delle fonti, reliability epistemica e instruction following a più vincoli.
- Preservati ID R01–R20/P01–P20/D01–D15/A01–A15/L01–L15/F01–F10/I01–I05 e scoring oggettivo, oracoli deterministici, limiti del sandbox, dati privati e protocollo dei tool.
- Il vecchio catalogo SHA da448acb... è archiviato in `benchmark/manifests/noema-v1.2-pre-hardness-revision-da448acb-seed100.json`; codice originale e snapshot pubblico in `.validation/acceptance-recovery/hardness-v2/`.
- **I punteggi v1.2 e v2.0 non sono confrontabili.** Il cambio di difficoltà non è una riduzione arbitraria degli score: per misurare discriminazione occorre ripetere il benchmark con modelli reali.
- La preparazione del sandbox Docker su Windows resta legata all'abilitazione manuale SVM nel firmware e al riavvio, altrimenti 35 prove P/D sono unsupported.

## Dataset v1.2 (2026-11-18) — controllo avversario delle prove e sicurezza

- Long-context: rimossi indicatori cronologici e valori costanti che permettevano scorciatoie a singola riga; rese necessarie verifiche su registrazioni collegate e condizioni indipendenti. Gli otto casi L02/L03/L04/L06/L08/L13/L14/L15 sono stati aggiornati, con successiva verifica delle restanti prove L.
- Reliability F01–F10: introdotti scenari di risolvibilità variabili per seed, evitando stati desumibili soltanto dall'ID; preservata la misura Brier e l'oracolo pubblico ricostruibile.
- Agentic A01–A15: risposte model-controlled vuote, non operative o malformate sono fallimenti valutati, non indisponibilità del verificatore.
- Grading del catalogo: introdotti limiti di dimensione e profondità JSON per impedire che risposte avversarie provochino errori d'infrastruttura non conteggiati.
- Integrazione: reject di stream SSE incompleti/filtrati, verifica dei conteggi token e redazione credenziali; preflight del contesto lungo più prudente.
- Sicurezza locale: discovery GET limitata a loopback, URL provider validati, protezione formula injection nei report CSV anche senza risultati.
- I manifest delle versioni precedenti restano storici; le nuove misure richiedono hash/versione v1.2 e non sono direttamente confrontabili con v1.1.

## Dataset v1.1 (2026-11-18) — correzioni che modificano i punteggi

- Debugging: potenziati i casi nascosti D01/D06 per intercettare i bug originali anche nei seed prima scoperti, senza cambiare i requisiti pubblici.
- Agentic: protocollo JSON per-turno allineato al runner, penalità per stato immutato, premi soltanto per progresso osservabile.
- Long-context: corretto il confronto degli elenchi ordinati; ridotta la possibilità di ricavare gli oracoli da posizioni e marcatori artificiali; stabilizzato il generatore per seed avversi.
- Reliability: corretto il credito eccessivo dato a risposte incoerenti, chiarito un caso ambiguo e mantenuta la misura Brier di calibrazione.
- Hash e manifest del dataset aggiornati. I run v1.0 non sono automaticamente comparabili ai run v1.1.

## 0.1.0 — NOEMA-100 Dataset v1.0

- Catalogo privato da 100 test, generatori deterministici e valutatori separati.
- Runner locale e CLI, FastAPI REST/SSE, SQLite persistente, report JSON/CSV/HTML/PDF.
- Adattatore OpenAI compatibile e protocollo agentico nativo/JSON.
- Dashboard dark responsive React/TypeScript.
- Misurazione separata delle performance, supporto NVML opzionale, sandbox Docker chiusa in caso di assenza.
