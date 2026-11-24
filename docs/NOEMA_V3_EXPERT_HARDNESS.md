# NOEMA-100 — Expert Hardness v3.0

## Scopo

La revisione v3.0 innalza la difficoltà **semantica** di ciascuno dei 100 casi,
non la sola lunghezza del prompt. L'obiettivo è discriminare capacità dei
modelli locali di pianificazione, composizione, astrazione, programmazione,
debugging, uso di tool, recupero di prove e affidabilità epistemica.

Un benchmark scritto per essere difficile **non è automaticamente dimostrato
difficile per GPT-6 o per qualunque altro modello**: la calibrazione empirica
richiede run reali su più modelli, seed e configurazioni uniformi. Il titolo
`expert` è una classificazione progettuale, non una misura di tasso d'errore.

## Requisiti di rilascio

1. I 100 ID e le sette famiglie restano invariati; ciascuno dei 100 casi deve
   introdurre un nuovo problema o nuove condizioni decisionali sostanziali.
2. Tutti i casi devono esporre `version="3.0"` e un livello progettuale
   `difficulty="expert"` oppure `"very_hard"`, mantenendo
   l'interfaccia precedente: R/L/F/I JSON, A tool native/JSON, P/D Python 3.12
   `solve(data:str)->str` confinato a Docker.
3. Ogni riferimento deve essere deterministico e calcolato da un oracolo
   verificabile; non si accettano arbitri LLM né risposte piantate nel prompt.
4. La graduazione deve distinguere errori del modello da guasti di
   infrastruttura, `unsupported` e timeout. Non trasformare un errore non
   valutato in uno zero fittizio e non assegnare successi ai casi P/D senza Docker.
5. Hidden cases e controesempi devono eliminare soluzioni superficiali:
   costanti, lookup diretto, greedy non valido, confusione temporale o delle
   priorità, risposte parziali e piani tool con precondizioni violate.
6. L01-L15 mantengono le fasce nominali ~8k/16k/32k/64k token; la difficoltà
   aumenta con più composizione e falsi riscontri, non con la sola lunghezza.
7. Il costo computazionale degli oracoli ufficiali deve restare ragionevole
   per verifica locale CPU; solo le risposte dell'utente/modello si eseguono
   nel sandbox Docker, mai sull'host.
8. Versione precedente 2.0, storico SQLite, manifest e sorgenti originali
   vanno preservati integralmente, senza riclassificare run storiche come 3.0.
9. Verificare più seed, reference=1, scorciatoie=non full, formato pubblico,
   determinismo, hash del nuovo catalogo e isolamento storico dei risultati.

## Archiviazione v2.0

Sorgenti fingerprintati, runtime, 50 file di test storici e impronte dei 100
prompt v2.0 sono salvati in
`benchmark/archives/noema-v2.0-seed100/`.
Manifest storico ripetuto in
`benchmark/manifests/noema-v2.0-seed100.json`.
Hash catalogo v2.0: `084edc805d9dd22ce0dd2d00927a9019c99858903a9e7f6bb1069423d1306df3`.

I test basati sulle specifiche v2 non devono verificare automaticamente il
dataset v3: verranno tenuti consultabili come test legacy e sostituiti, nella
suite di rilascio v3, da prove equivalenti o più forti. La mancata esecuzione
di test legacy va documentata esplicitamente; non si dichiarano superati.

Dodici file di test legati ai contratti v1.3/v1.4/v2.0 sono stati rinominati
con prefisso `legacy_`, così non vengono eseguiti erroneamente contro le
specifiche v3. Il contenuto precedente è anche conservato nei 50 snapshot
`*.py.v2snapshot` dell'archivio v2. Elenco dei dodici file:
`.validation/acceptance-recovery/noema-v3-hardness/legacy-test-migration.txt`.
I nuovi test v3 sono eseguiti **in aggiunta** ai test trasversali runtime/API,
non al posto dell'intera suite di integrazione.

## Protocollo di calibrazione empirica successivo

Per stabilire se v3.0 è difficile anche per modelli di fascia alta, eseguire
lo stesso manifesto congelato con almeno tre seed indipendenti, più
ripetizioni, identici timeout/tool schema, e registrare i punteggi per
categoria, latenza, token di reasoning, failure types e pass rate per singolo
caso. Distinguere problemi irrisolvibili in modo oggettivo dai problemi
semplicemente troppo costosi in token. Richiedere che l'oracolo/reference
risolva il 100% dei problemi prima di qualsiasi confronto fra modelli.

## Stato

### Manifest deterministico

Dataset corrente: **3.0**.
Fingerprint seed100: `60a98cbacee04e1a11cb26d8caa253a2adfabac2f38ceb017533735f0a3267ef`.
Il primo fingerprint v3 preliminare è stato invalidato perché il confronto
tra processi con `PYTHONHASHSEED=0` e `1` ha scoperto un ordine non
deterministico in R19 (rivalità espresse con `frozenset`) e L07 (selezione
servizi da un `set`). Entrambi i difetti sono stati corretti nei generatori.
Il fingerprint definitivo è identico in due processi separati e viene
ricontrollato automaticamente, su cinque seed, anche per contenuti privati
e risposte degli oracoli da `tests/test_difficulty_v3_crossprocess.py`.
Il primo manifest preliminare invalido è conservato come ricevuta in
`.validation/acceptance-recovery/noema-v3-hardness/invalidated-unreleased-v3-*.json`.

### Prove per categoria

| Famiglia | Evidenza CPU indipendente | Misure progettuali |
| --- | --- | --- |
| R01–R20 | Risoluzione dal solo prompt pubblico su 5 seed: 100/100; 100 mutazioni di risposta rifiutate | Conteggi vincolati, ricerca combinatoria, inferenza controfattuale, SAT/XOR, frazioni e grafi |
| P01–P20 | Nuovi oracoli indipendenti e regressioni algoritmiche: 29/29 test dedicati | 20 input privati per prova (400/seed), vs 12 nel dataset precedente; reference non identica al candidato non attendibile |
| D01–D15 | 100 seed × 15 casi × 4 varianti = 6.000 confronti trusted; nessun mutante difettoso sfuggito | 3 difetti interagenti per programma, 23 input privati per caso |
| A01–A15 | 1.000 seed × 15 piani = 15.000 piani corretti; 165.930 azioni tool accettate | Massimo 14 azioni di riferimento, entro il limite operativo di 15; permessi, finestre, rischio, rollback e checkpoint |
| L01–L15 | 75/75 ricostruzioni da prompt pubblico sui 5 seed principali e 750/750 holdout su 50 seed | Ogni risposta dipende da almeno 2 emendamenti autenticati, più doppia provenienza; 1.500/1.500 prompt con tokenizer ufficiale base Qwen entro ±10% delle fasce nominali |
| F01–F10 | 1.000 dossier in 100 seed con oracle ricostruito solo dal prompt | Quattro stati epistemici bilanciati, vincoli interi esatti e posterior bayesiano con `Fraction` |
| I01–I05 | 505/505 casi su 101 seed con solver pubblico indipendente | Revoche, catene di precedenza, aritmetica firmata, alias e policy a più livelli |

Queste sono prove di integrità degli oracoli e di aumento strutturale della
difficoltà, **non** punteggi reali di LLM. Il tokenizzatore Qwen qui citato
è un riferimento offline; non identifica il tokenizer effettivamente usato
da un provider.

### Compatibilità e copertura

- I casi v3 utilizzano 90 tag `expert` e 10 tag `very_hard`.
- Le risposte sbagliate o fuori schema non possono ottenere punteggio pieno.
- Dodici file di test di compatibilità congelati a specifiche precedenti e il
  file `sandbox/tests/test_programming.py` (13 file in totale) sono mantenuti
  con prefisso `legacy_`;
  i 12 test generici di isolamento Docker che quest'ultimo conteneva sono
  ancora attivi in `sandbox/tests/test_sandbox_core.py`.
- Il nuovo dataset non sovrascrive nessuna run SQLite precedente e il ranking
  non deve mescolare versioni 2.0 e 3.0.
- Senza Docker non si devono dichiarare superati i 35 casi P/D da risposte
  arbitrarie del modello. La reference trusted viene verificata con CPU;
  il candidato reale viene eseguito esclusivamente dal sandbox Docker.

### Accettazione finale — 23 novembre 2026

**Verdetto software:** `PASS_NOEMA_V3_EXPERT_HARDNESS_FROZEN` (exit code 0).

Suite Python completa lanciata dopo la correzione dell'ordine non
deterministico in R19/L07, il refreeze del manifest e la migrazione dei test
legacy, con `NOEMA_HOME` e lock di inferenza isolati:

```text
706 passed, 9 skipped, 1 warning, 3443 subtests passed in 371.09s (0:06:11)
NOEMA_V3_FINAL_PYTEST_EXIT=0
```

La build frontend Vite/TypeScript è PASS e i quattro test di integrità dei
punteggi frontend sono PASS. Controllo sulla stabilità tra processi: cinque
seed (0, 42, 100, 2027, 99173), `PYTHONHASHSEED=0` e `1`; fingerprint
pubblico, input privati e risposte reference identici, zero drift.

Il verificatore di sola lettura
`.validation/acceptance-recovery/noema-v3-hardness/verify_v3_release.py`
ha restituito `PASS_NOEMA_V3_EXPERT_HARDNESS_FROZEN` e verificato:

- 100/100 nuove versioni di caso, 100/100 prompt diversi dalla v2, manifesto
  identico ai sorgenti/oracoli eseguibili e a quello storico v3 registrato;
- 13 sorgenti fingerprintati v2 e 50 fonti di test legacy conservati byte
  per byte, hash v2 `084edc80…1306df3` invariato;
- presenza e attestazione dei quattro hash runtime (runner, scoring,
  adattatore OpenAI e sandbox), oltre al bundle frontend prodotto;
- database produzione `data/noema.sqlite3` intatto (2.076.672 byte, modifica
  UTC 2026-11-19T06:19:21.5124535Z); porte 8000 e 8765 rispettate,
  8893/8894 non in ascolto, `pyproject.toml` invariato.

Prove e ricevute consultabili:

- `.validation/acceptance-recovery/noema-v3-hardness/pytest-v3-final.log`
- `.validation/acceptance-recovery/noema-v3-hardness/hardness-profile-seed100.json`
- `.validation/acceptance-recovery/noema-v3-hardness/final-release-receipt.json`
- `.validation/acceptance-recovery/noema-v3-hardness/cross-process-drift.json`

I 9 skip e il warning Starlette sono dichiarati, non considerati superati.
L'accettazione non esegue Docker né le risposte di modelli reali e quindi
non dimostra che GPT-6 o un modello locale fallirebbe questi test: per
certificarne la difficoltà empirica servono run indipendenti su modelli
concreti e controlli hardware/quantizzazione comparabili.
