# Versione del 03/12/2026: Looped MiniPLE + embedding a bigrammi

Questa cartella spiega **la nuova idea** (una tabella di bigrammi aggiunta al modello looped), **come è stata implementata nel loop** e **cosa ci aspettiamo che migliori**.

Le istruzioni per la run su GPU sono in [`RUN_ON_GPU.md`](RUN_ON_GPU.md).

Il codice è sul branch **`exp/loop-bigram`**, come previsto dal flusso di lavoro in [`../README.md`](../README.md): una nuova idea che cambia il codice ha il suo branch `exp/<nome>`.

> **Stato (03/12):** codice scritto e verificato **solo su CPU** (test superati, launcher provato a secco). **Niente è ancora girato su GPU**, quindi non ci sono ancora risultati.

---

## 1. L'idea in parole semplici

**Cos'è un bigramma.** È una coppia di token consecutivi, ad esempio "New" → "York", "of" → "the", "Ital" → "ian". Molto di quello che un modello linguistico impara all'inizio è proprio questo: *dopo questo token, di solito viene quello*.

**Come lo impara oggi il modello.** Il modello del prof vede ogni token **da solo** all'ingresso: l'embedding di "York" è lo stesso dopo "New" e dopo "Duke of". Per capire che "York" segue "New", il modello deve **calcolarlo**: un'attention guarda il token precedente, poi i layer combinano le due informazioni. Questo costa **profondità e calcolo** in ogni layer iniziale, per ogni token, per sempre.

**L'idea.** Diamo al modello una **tabella di memoria** in cui ogni coppia *(token precedente, token attuale)* ha un suo vettore imparato. Questo vettore viene **sommato all'ingresso** del modello, insieme al normale embedding del token. Così, fin dal primo layer, "York dopo New" e "York dopo Duke of" hanno già una rappresentazione diversa.

In una frase:
> **Il loop dà al modello più calcolo senza aggiungere parametri. Il bigramma gli dà più memoria senza aggiungere calcolo.**

Le due idee sono **complementari**, ed è per questo che le uniamo. Il modello looped K=2 naive usa 146.496.016 parametri, ma la banda arriva a **161.145.617**: restano circa 14,6 milioni di parametri inutilizzati. La tabella dei bigrammi ne usa 12,7 milioni.

**Non è un'idea inventata da zero.** Il README del prof cita le **"n-gram features"** tra le idee ammesse per la Track A. In letteratura esistono lavori simili:
- l'hashing trick per gli n-grammi (fastText);
- le *hash embeddings*;
- lavori recenti che aggiungono all'input embedding di n-grammi con hashing (ad esempio *Over-Tokenized Transformer*, 2025).

Prima del report finale conviene verificare e citare con precisione le fonti.

---

## 2. Il problema delle coppie: l'hashing

Il vocabolario ha 32.768 token, quindi le coppie possibili sono 32.768² ≈ **1,07 miliardi**. Una tabella con una riga per coppia sarebbe enorme.

**Soluzione: l'hashing.** Una formula fissa trasforma ogni coppia in un numero di riga tra 0 e 98.302:

```
riga = ((token_attuale × 36313) XOR (token_precedente × 27191)) mod 98303
```

- La **stessa coppia** finisce **sempre nella stessa riga**, quindi la riga può imparare qualcosa su quella coppia.
- Le coppie sono molte più delle righe, quindi **più coppie condividono una riga** (collisioni). Non è grave, per due motivi:
  - le frequenze delle coppie seguono la legge di Zipf: poche coppie frequenti coprono gran parte del testo, ed essendo viste molto più spesso "vincono" la loro riga;
  - le coppie rare che collidono aggiungono solo un po' di rumore, che il resto del modello impara a ignorare.
- **Primo token della sequenza.** Non ha un token precedente, quindi usa una **riga riservata**, l'ultima (98.303).

**Perché 98.304 righe da 128 numeri, e non vettori da 640?** Il residual stream del modello è largo 640. Con vettori da 640 lo stesso budget di parametri darebbe solo circa 19.700 righe, cioè troppe collisioni. Usiamo invece:
- vettori piccoli (128), quindi **molte righe** (98.304);
- una piccola matrice `128 → 640` condivisa da tutte le righe, che li porta alla larghezza del modello.

È la stessa tecnica "fattorizzata" usata dagli embedding più grandi.

---

## 3. Come è stata implementata nel loop

### 3.1 Dove entra il bigramma

```
token ids ──► token_embedding × √640 ─┐
          │                           ├─(+)──► Prelude  blocchi 0–5    x1
          └► hash(prec, att) ─► tabella bigrammi (98.304×128) ─► proiezione 128→640 ─┘
                                                                 Core     blocchi 6–13   x2  (loop K=2)
                                                                 Coda     blocchi 14–17  x1
                                                                 final_norm ─► testa (legata al token_embedding)
```

- Il vettore del bigramma si somma **una sola volta**, all'ingresso del residual stream, prima del prelude.
- **Tutti i passaggi del loop lo vedono**, perché viaggia nel residual stream insieme al resto.
- Il **PLE** (Per-Layer Embeddings del prof) **non cambia**: continua a usare il solo token attuale.
- La **testa di output** non cambia: resta legata al `token_embedding`. La tabella dei bigrammi serve solo in ingresso.

### 3.2 Le modifiche al codice

| File | Modifica |
|---|---|
| `model.py` | Tre nuovi campi di configurazione:<br>• `bigram_buckets` (0 = spento, il default);<br>• `bigram_dim`;<br>• `bigram_mode` (`bigram` o `unigram` per l'ablation).<br>Due nuovi moduli: `bigram_embedding` (tabella) e `bigram_proj` (proiezione).<br>La funzione `bigram_ids()` calcola l'hash.<br>In `_decoder` c'è la somma all'ingresso. `forward_cached` accetta il token precedente per la generazione. |
| `train.py` | Flag `--bigram-buckets`, `--bigram-dim` e `--bigram-mode`. Controllo che la configurazione non cambi in un `--resume`. Nel log stampa la dimensione della tabella. |
| `scripts/train.sh` | Variabili d'ambiente `BIGRAM_BUCKETS` (default 0), `BIGRAM_DIM` e `BIGRAM_MODE`. Con il default il comando è identico a prima, quindi il contratto del prof e `check_starter.py` restano validi. |
| `inference.py` | Il generatore con KV cache tiene in memoria il token precedente (`self.prev`), sia tra i blocchi del prefill sia a ogni passo di decodifica. È compatibile con il CUDA graph. |
| `scripts/pilot_bigram.sh` | Lancia le run del pilot a coppie (vedi sezione 5). |
| `scripts/summarize_bigram.py` | Calcola in automatico gli effetti accoppiati, il rumore tra seed e l'ablation. |
| `tests/test_bigram.py` | 10 test su CPU (vedi sezione 3.5). |

**Con `bigram_buckets=0` il modello è esattamente quello di prima.** Ha gli stessi parametri e gli stessi pesi, e i checkpoint vecchi si caricano ancora.

### 3.3 Il confronto equo: stesso seed, unica differenza il bigramma

Lorenzo ha chiesto di poter confrontare le due versioni con lo stesso seed, in modo che *"il confronto sia effettivamente solo su quanto fa la differenza aggiungere i bigrammi"*. Per farlo non basta passare lo stesso `--seed`: aggiungere moduli al modello consuma numeri casuali e **sposterebbe tutto il resto**:
- i pesi iniziali degli altri layer;
- l'ordine dei dati;
- i candidati del sampled softmax.

Per evitarlo abbiamo preso tre accorgimenti:

1. **La tabella viene creata dopo tutto il resto.** Prima si costruisce e si inizializza il modello base, esattamente come senza bigramma. Solo dopo si aggiungono i due moduli nuovi.
2. **La tabella usa un generatore casuale privato** (`torch.Generator`). Questo generatore è derivato dal seed della run, ma separato da quello globale. La creazione dei moduli avviene dentro `torch.random.fork_rng`, quindi **il generatore globale resta identico**. Ne segue che, con lo stesso seed:
   - tutti i pesi del modello base sono **bit per bit identici**;
   - l'ordine dei dati e i candidati del sampled softmax sono identici.
3. **La proiezione `128 → 640` parte da zero.** Al passo 0 il bigramma contribuisce esattamente 0, quindi il modello con bigramma calcola **la stessa identica funzione** del modello senza: stessa loss e stesse uscite. Durante il training la proiezione si "apre" solo se il bigramma è utile. Il modello del prof usa la stessa idea per le proiezioni residue (`out_proj` e `fc2` partono da zero).

Le due run di una coppia partono quindi **dallo stesso punto** e vedono **gli stessi dati nello stesso ordine**. L'unica differenza è che una delle due ha la tabella. Dopo il primo passo le traiettorie si separano: è esattamente l'effetto che vogliamo misurare.

### 3.4 L'ottimizzatore

Il modello del prof usa Muon per le matrici "nascoste" e AdamW per gli embedding e le norme. Le due parti nuove seguono la stessa regola:
- la **tabella** è un `nn.Embedding`, quindi usa **AdamW**, come il `token_embedding` e la tabella PLE (senza weight decay);
- la **proiezione** è una matrice 2-D, quindi usa **Muon**, come le altre proiezioni lineari.

`muon.py` non è stato modificato: assegna da solo i due moduli al gruppo giusto, e un test lo controlla.

### 3.5 Le verifiche fatte (solo CPU)

`tests/test_bigram.py` contiene 10 test, tutti superati:

| Test | Cosa controlla |
|---|---|
| Conteggio parametri | Valori esatti per K=1, K=2 naive, K=2 cond e K=3 cond con bigramma, e per l'ablation unigram. Tutti nella banda. |
| Default invariato | Senza bigramma ci sono 146.496.016 parametri, e i checkpoint vecchi (senza i campi nuovi) si caricano. |
| **Stesso seed** | Tutti i pesi base sono identici con e senza tabella, lo stato del generatore globale è identico, e con un seed diverso la tabella è diversa. |
| **Funzione identica al passo 0** | Uscite e loss sono identiche con e senza tabella all'inizializzazione. |
| Hash | Righe nel range, riga riservata solo in posizione 0, la stessa coppia dà la stessa riga, la riga dipende dal token precedente. Il prefill a blocchi dà le stesse righe della sequenza intera. |
| Causalità | Con il bigramma attivo, cambiare il token *t* non cambia nessuna uscita prima di *t*. |
| Ottimizzatore | La tabella va in AdamW e la proiezione in Muon. I gradienti arrivano alla tabella e la loss scende. |
| Checkpoint | Salvataggio e ricaricamento danno lo stesso modello. Un checkpoint con bigramma non si carica in un modello senza. |
| Configurazioni sbagliate | Vengono rifiutate. |
| Flag di `train.py` | Vengono letti correttamente, con default 0. |

Altre verifiche:
- **Suite completa: 57 test su 60 passano.** I 3 che falliscono sono i soliti test del prof che falliscono solo su Windows (symlink e file bloccato), già spiegati in [`../versione_29-11_con_k3/README.md`](../versione_29-11_con_k3/README.md).
- `check_starter.py` passa.
- `scripts/pilot_bigram.sh` è stato provato con GPU e Python finti. Abbiamo controllato i flag passati a ogni run, il salto delle run finite, il nuovo tentativo di una run fallita e il riepilogo finale.

**Cosa non è stato verificato:**
- `torch.compile` e FlashAttention su GPU, perché su CPU non ci sono;
- la generazione con KV cache su GPU. La logica del token precedente è testata a livello di hash, ma non con la cache vera.

---

## 4. Parametri

| Modello | Parametri | Margine rispetto al massimo (161.145.617) |
|---|---:|---:|
| K=2 naive (round 2) | 146.496.016 | 14.649.601 |
| **K=2 naive + bigramma** (98.304×128 + 128×640) | **159.160.848** | 1.984.769 |
| K=2 cond + bigramma | 159.833.168 | 1.312.449 |
| K=3 cond + bigramma | 160.505.488 | 640.129 |
| K=1 (prof) + bigramma | 159.160.848 | 1.984.769 |
| K=2 naive + **unigram** (32.768×384 + 384×640, ablation) | 159.324.688 | 1.820.929 |

La tabella aggiunge **12.664.832 parametri** (+8,6%). Le regole contano ogni riga della tabella ("every learned lookup entry counts"), e il conteggio lo fa.

---

## 5. Il pilot: cosa misuriamo

Usiamo la stessa ricetta dei round precedenti: 1.000 step, **163.840.000 token**, validazione ogni 250 step. Il modello di base è **K=2 naive**, il candidato consigliato per il 3B.

| # | Run | Bigramma | Seed | A cosa serve |
|---|---|---|---|---|
| 1 | `pilot_loop_naive` | no | 1337 | Base della coppia 1, rifatta **sulla stessa macchina** |
| 2 | `pilot_loop_naive_bigram` | **sì** | 1337 | Coppia 1: effetto del bigramma |
| 3 | `pilot_loop_naive_s1338` | no | 1338 | Base della coppia 2, e anche il **secondo seed del naive** che mancava dal round 2 |
| 4 | `pilot_loop_naive_bigram_s1338` | **sì** | 1338 | Coppia 2: replica con un altro seed |
| 5 | `pilot_loop_naive_unigram` | unigram | 1337 | **Ablation**: tabella della stessa grandezza, ma indicizzata solo dal token attuale |
| 6–7 | `pilot_control`, `pilot_control_bigram` | no / sì | 1337 | Opzionali (`INCLUDE_K1=1`): il bigramma aiuta anche senza loop? |

**Perché rifacciamo la run senza bigramma, se il naive seed 1337 c'è già?** Il round 2 ha mostrato che la stessa run ripetuta può differire di circa 0,0014, e quella run era su un'altra macchina. Il confronto pulito è **sulla stessa macchina, nella stessa sessione**.

**Perché l'ablation unigram?** Aggiungere 12,7M parametri potrebbe aiutare *qualunque cosa contengano*. La tabella unigram ha la stessa grandezza ma vede solo il token attuale, cioè niente contesto. Se il bigramma batte l'unigram, il guadagno viene davvero **dall'informazione sul token precedente** e non solo da "più parametri". Il modello ha già una memoria per-token (il PLE), quindi ci aspettiamo che l'unigram aiuti poco.

### Come leggere i risultati

`scripts/summarize_bigram.py` stampa questi numeri in automatico:

- **Effetto del bigramma** = CE(con bigramma) − CE(senza), per ogni seed. Negativo vuol dire meglio.
- **Rumore tra seed** = |naive_1338 − naive_1337|.
- **Il bigramma è convincente se** l'effetto è negativo **su entrambi i seed** ed è **chiaramente più grande del rumore**.
- **Bigramma − unigram < 0**: conta il contesto, non solo i parametri.
- **Velocità**: ci aspettiamo tok/s praticamente uguali (vedi sezione 6). Se calano molto, qualcosa non va.

Se il bigramma è convincente, il candidato per il 3B diventa **K=2 naive + bigramma** (159.160.848 parametri, ~19 ore come il K=2 naive). Nel report bisognerà presentarlo come **due modifiche separate, ognuna con la sua ablation**:
- il loop rispetto alla control (round 2);
- il bigramma rispetto al loop (questo pilot).

---

## 6. I miglioramenti teorici

1. **Memoria a basso costo per le statistiche locali.** Molta della loss iniziale di un modello linguistico dipende da regolarità brevi (parole spezzate in più token, espressioni fisse, punteggiatura). Una tabella le **memorizza direttamente**, invece di ricostruirle ogni volta con attention e MLP.
2. **Libera capacità nei primi layer.** Se il token precedente è già "dentro" l'ingresso, i primi layer non devono più spendere attention per recuperarlo, e possono dedicarsi a relazioni a più lunga distanza. Nel modello looped questo si somma: i passaggi ripetuti del core partono da una rappresentazione già più ricca.
3. **Quasi nessun calcolo in più.** Per ogni token servono una lettura nella tabella e una moltiplicazione `128 × 640`, cioè circa 82.000 operazioni. È **circa lo 0,06%** del calcolo del modello K=2. Il loop invece costa circa +80% di tempo. Ci aspettiamo quindi gli stessi tok/s del K=2 naive. La memoria GPU in più è trascurabile: circa 200 MB tra pesi, gradienti e stati di AdamW.
4. **Usa il budget di parametri che avanzava.** Il K=2 naive usa 146,5M parametri su 161,1M ammessi. Il bigramma riempie quello spazio con qualcosa di utile, restando nella banda.
5. **Complementare al loop.** Il loop aggiunge **calcolo** (più profondità) e il bigramma aggiunge **memoria** (più conoscenza da consultare). Sono due assi diversi, quindi gli effetti potrebbero sommarsi. Il pilot lo misura.

### Rischi e limiti (da dire onestamente nel report)

- **L'effetto potrebbe ridursi col training lungo.** Il bigramma aiuta soprattutto a imparare **in fretta** le statistiche locali. Con 3 miliardi di token il modello potrebbe impararle comunque, quindi un guadagno nel pilot (164M token) non garantisce un guadagno uguale nel 3B.
- **Collisioni.** Con 98.304 righe molte coppie rare condividono una riga. Righe più numerose aiuterebbero, ma la banda dei parametri lo impedisce.
- **Sovrapposizione con il PLE.** Il PLE è già una memoria per-token, ma senza contesto. L'ablation unigram serve proprio a separare i due contributi.
- **Due modifiche insieme.** Le regole chiedono "una modifica piccola e testabile". Per questo ogni modifica ha la sua ablation, e i risultati vanno presentati separatamente.
- **Aggiornamenti sparsi.** Ogni riga della tabella riceve gradiente solo quando la sua coppia compare. AdamW gestisce bene questa situazione, ma per le righe rare l'apprendimento è lento.

### Possibili estensioni (non implementate)

- Trigrammi, cioè i due token precedenti, in una seconda tabella.
- Reiniettare il bigramma anche all'ingresso di ogni passaggio del loop.
- Usare il bigramma anche nel PLE.

Prima conviene vedere se la versione semplice funziona.
