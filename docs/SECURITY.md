# Sicurezza e privacy

NOEMA-100 ascolta per impostazione predefinita su `127.0.0.1:8765`. Non utilizza telemetria, servizi cloud obbligatori o pubblicazione dei report. Un endpoint diverso da localhost è configurabile solo tramite un'azione esplicita dell'utente.

I prompt comunicati ai provider sono costruiti con una allowlist di campi pubblici. Gli oracoli privati e i test nascosti rimangono nei moduli locali; gli output diagnostici e le risposte dei modelli sono conservati nel database SQLite locale e non vengono trasmessi a un giudice LLM.

La sandbox usa Docker con `--network none`, root filesystem in sola lettura, user non privilegiato, capacità eliminate, `no-new-privileges`, limiti RAM/CPU/processi, tempfs temporanea e mount in sola lettura con la sola risposta e l'harness. Gli output sono limitati e ogni input viene valutato in un container separato. Nessun output previsto dei test nascosti entra nel container. Senza daemon Docker e immagine locale la sandbox fallisce in modo chiuso: non esegue codice sul processo host.

**Limite importante:** i container condividono il kernel dell'host Docker; non costituiscono una garanzia di isolamento assoluto contro exploit del kernel. Usa un daemon Docker aggiornato, un'immagine verificata e un host di sviluppo non privilegiato. Non montare cartelle personali, segreti o socket Docker nella sandbox. Il monitoraggio GPU NVML, quando disponibile, legge il dispositivo locale e può includere altri processi.

Gli URL dei server di inferenza sono scelti dall'utente. Inserire un endpoint cloud comporta l'invio dei prompt a quel provider: controlla il valore `base_url` prima di avviare un benchmark privato. Le chiavi API eventuali sono registrate localmente in SQLite, non sono mostrate dall'API di lettura dei modelli e non sono incluse nei report. Proteggi la cartella `data/` con i permessi del tuo account Windows.
