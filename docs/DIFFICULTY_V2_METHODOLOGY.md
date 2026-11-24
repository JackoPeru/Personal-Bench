# NOEMA-100 — metodologia della revisione hard (dataset 2.0)

## Motivo e obiettivo

La versione precedente ha mostrato un *ceiling effect*: un Qwen 27B locale
ha superato tutte le 65 prove eseguibili senza sandbox Docker, secondo
l'osservazione dell'utente. Questo è un segnale per aumentare la capacità
discriminante, **non una prova** che tutte le categorie fossero corrette al
100% o che i 35 casi P/D fossero stati eseguiti.

La revisione v2.0 mantiene **100 test**, sette categorie, grading
deterministico e indipendente. L'aumento della difficoltà deve riguardare
la soluzione, non fattori estranei come risposte volutamente ambigue,
richieste di conoscenze correnti, fragilità del parser o limiti hardware
arbitrari.

## Criteri di qualità

1. **Reasoning (R01–R20).** Problemi a più vincoli e passaggi, con
   spazio di ricerca e controesempi strutturati; oracoli algoritmici
   esatti e tie-break pubblici.
2. **Programming (P01–P20).** Specifiche algoritmiche non banali,
   verifiche private con edge-case, invarianti e distribuzioni difficili
   da risolvere con output costanti. Il modello restituisce codice
   solve(data: str) -> str; viene eseguito **solo** in Docker.
3. **Debugging (D01–D15).** Diagnosi di più difetti interdipendenti,
   correzione funzionale su casi nascosti e controlli negativi per
   riparazioni parziali. Anche qui codice esclusivamente in sandbox.
4. **Agentic (A01–A15).** Piani causali dipendenti dallo stato, vincoli
   sulle operazioni, precondizioni, possibili conflitti e verifica dello
   stato finale. Non attribuire credito per sola spiegazione.
5. **Long Context (L01–L15).** Evidenza strutturata: join, precedenza
   temporale, revisioni e distrattori vicini, mantenendo il budget
   nominale ~8k/16k/32k/64k. Non aumentare il volume come sostituto
   del ragionamento.
6. **Reliability (F01–F10).** Ambiguità epistemica risolvibile con
   regole esplicite, precedenza delle fonti, contraddizioni, evidenze
   insufficienti e calibrazione. Nessuna penalità per astensione
   corretta in assenza di informazioni sufficienti.
7. **Instruction Following (I01–I05).** Trasformazioni composizionali
   con molti vincoli congiunti, precedenza formale, ordinamento,
   deduplicazione, arrotondamento e stati intermedi verificabili.

Tutti i casi devono cambiare **versione per-caso** e prompt pubblico
rispetto al manifest archiviato; la nuova versione globale è **2.0**.
Gli identificativi e la distribuzione delle categorie non devono
cambiare. Il SHA-256 del catalogo include anche sorgenti dei grader,
così un benchmark v1.2 non è comparabile a un v2.0.

## Antiscorciatoie e calibrazione

- Gli oracoli corretti devono ottenere score=1.0.
- Risposte costanti, vuote, con schema errato, che ignorano i vincoli
  o che sfruttano una sola proprietà superficiale non devono ottenere
  punteggio pieno.
- I test per codice includono input pubblici e *hidden* distinti.
  I dati privati rimangono locali ai grader e non passano al provider.
- La generazione deve essere riproducibile fra processi e su seed
  differenti; nessuna chiamata a servizi esterni per creare l'oracolo.
- Il punteggio non deve essere abbassato artificialmente. La
  discriminazione reale va misurata ripetendo il benchmark con i
  modelli interessati e confrontando la nuova distribuzione di score.
- Si conserva l'aggregazione per test/ripetizioni e il vincolo di
  score ufficiale soltanto su **100/100 graded**, run completed e
  provider non synthetic.

## Rischi e limiti espliciti

- Il tokenizer pubblico Qwen non certifica quello effettivo del
  provider custom EXL3: le lunghezze Long Context rimangono
  approssimate al tokenizer pubblico anche dopo le prove offline.
- Sul PC Windows il backend WSL2/Docker è installato ma AMD SVM nel
  BIOS risulta disabilitato fino a riavvio manuale. In assenza di
  daemon realmente operativo, P/D resta unsupported e il backend
  deve evitare le chiamate al provider per quei 35 test.
- Le prove con provider simulato confermano il funzionamento del
  software, non l'intelligenza o il throughput di un modello locale.
- I punteggi storici, i manifest e gli screenshot non sono eliminati
  o interpretati come prove della nuova versione.

## Evidenze della transizione

I file della versione originaria sono stati salvati sotto
.validation/acceptance-recovery/hardness-v2/baseline-source/ con
inventario SHA-256; il suo manifest è archiviato in
benchmark/manifests/noema-v1.2-pre-hardness-revision-da448acb-seed100.json.

Una volta congelati i nuovi generatori, il controllo
.validation/acceptance-recovery/hardness-v2/audit_hardness_delta.py
verifica versione globale, manifest attuale, 100 ID unici, cambiamento
dei 100 prompt e versioni, categorie, grade dei riferimenti non-P/D
e resistenza a un'invalid sentinel. I test di categoria, inclusi gli
oracoli indipendenti P/D CPU-only, completano la verifica.

**La difficoltà di un benchmark non si deduce dal suo nome o dalla
lunghezza dei prompt:** solo un successivo confronto controllato fra
modelli reali può quantificarne la capacità discriminante.
