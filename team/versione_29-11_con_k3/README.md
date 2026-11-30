# Versione del 29/11/2026: pilot round 2 con K=3

Questo file spiega **l'idea del progetto**, **cosa è cambiato il 29/11** e **in cosa questa versione differisce da quella di Lorenzo** (`lawrencee7/miniple-looped`, commit `1b8e009`).

> **Aggiornamento 30/11:** il pilot è stato eseguito su GPU (6 run su 6). I risultati sono in [`results_round2/README.md`](results_round2/README.md). Le frasi "niente è ancora girato su GPU" qui sotto descrivono la situazione del 29/11.

Per eseguire il pilot su GPU, le istruzioni sono in [`../RUN_ON_GPU.md`](../RUN_ON_GPU.md).

---

## 1. L'idea: il "Looped MiniPLE"

**Il problema.** Il prof ci dà un modello linguistico da **146,5 milioni di parametri** con **18 strati** (layer), ognuno usato una sola volta. Dobbiamo migliorarlo cambiando **una sola cosa**, con questi vincoli:
- non superare **161 milioni** di parametri;
- usare sempre gli stessi **2.999.910.400 token** di training (Track A: CE più bassa a parità di token).

**L'idea di Lorenzo.** Un modello "pensa" di più se ha più strati, ma più strati costano parametri. Il trucco è **far passare i dati due volte negli stessi strati centrali**. Le regole dicono che i pesi condivisi contano **una volta sola**, quindi otteniamo più profondità di calcolo quasi senza aggiungere parametri.

```
Prelude   strati 0–5   (GG LLLG)    x1
Core      strati 6–13  (LLLG LLLG)  xK   <- stessi pesi, ripetuti K volte
Coda      strati 14–17 (LLLG)       x1
```

| K | Cos'è | Strati "virtuali" | Parametri unici |
|---|---|---:|---:|
| 1 | Modello originale del prof (control) | 18 | 146.496.016 |
| 2 | Modello di Lorenzo (step-conditioned) | 26 | 147.168.336 |
| 2 naive | Ablation: loop senza moduli per-giro | 26 | 146.496.016 |
| **3** | **Novità del 29/11**: il core gira 3 volte | 34 | 147.840.656 |

Tutti questi conteggi sono stati verificati sulla CPU e stanno nella banda ammessa (131.846.415–161.145.617).

**Step conditioning.** Dal secondo giro in poi, ogni strato del core usa delle **sue** piccole normalizzazioni (RMSNorm, QK-norm), i suoi attention sink e il suo gate PLE. Le matrici grandi invece restano condivise. Così lo strato "sa" a che giro si trova e può **raffinare** invece di ripetere. Costa +672.320 parametri per giro extra (+0,46%).

**Ablation "naive".** Fa lo stesso loop ma senza i moduli per-giro. Serve a capire se il guadagno viene **dalla profondità in più** o **dal conditioning**.

**Costo.** Circa il 44% di calcolo in più per token con K=2 (e circa l'89% con K=3), quindi il training è più lento. La Track A fissa i token e non il tempo, quindi è ammesso, ma nel report va dichiarato.

**Risultato di Lorenzo (pilot round 1, 164M token, un solo seed):** control 3,770203 vs looped K=2 3,756036, cioè **−0,0142**. È promettente ma preliminare: un solo seed e nessuna ablation.

---

## 2. Cosa è cambiato rispetto alla versione di Lorenzo

> **Il modello è identico.** `model.py`, `train.py`, `inference.py` e i test sono esattamente quelli di Lorenzo; l'architettura non è stata toccata. Le differenze sono le cinque che seguono.

### 2.1 Nuova versione del prof (v1.1.0, 23/11/2026)
Lorenzo lavorava sulla v1.0.2. I suoi 5 commit sono stati riportati sopra la v1.1.0 **senza nessun conflitto**, e restano a suo nome.

La v1.1.0 cambia tre cose importanti:

| | Prima (v1.0.2) | Ora (v1.1.0) |
|---|---|---|
| Dati di training | Da ricostruire con `prepare_data.py` (~4 ore) | Si scaricano già pronti: `python scripts/download_data.py` |
| Control 3B | Da allenare noi (~11 ore GPU) | **Vale la baseline del prof** (`baselines/3b`), se gli hash dei dati coincidono con `baselines/3b/data.sha256` |
| Target CE | 3,0081611946225166 | **3,0082439556717873** |

In pratica risparmiamo circa **11 ore GPU (~3,30 $)**: nel 3B alleniamo solo il modello looped.

### 2.2 Pilot "round 2": le prove che mancavano
I parametri sono **gli stessi del pilot di Lorenzo**: 1.000 step, **163.840.000 token**, validazione ogni 250 step. Non sono i 3 miliardi: nel log deve comparire `step .../1000`.

| # | Run | K | Seed | A cosa serve |
|---|---|---|---|---|
| 1 | `pilot_control` | 1 | 1337 | Rifatta sulla stessa macchina: deve tornare ≈ 3,770203 |
| 2 | `pilot_looped_cond` | 2 | 1337 | Deve tornare ≈ 3,756036 |
| 3 | `pilot_looped_naive` | 2 (naive) | 1337 | **Ablation**: da Lorenzo era andata in OOM |
| 4 | `pilot_control_s1338` | 1 | 1338 | Misura il rumore tra seed |
| 5 | `pilot_looped_cond_s1338` | 2 | 1338 | Replica con il secondo seed |
| 6 | **`pilot_looped_cond_k3`** | **3** | 1337 | **Dose-risposta**: più loop = più miglioramento? |

File nuovi:
- `scripts/pilot_round2.sh` lancia le 6 run in ordine di priorità. Salta quelle già finite, conserva quelle fallite (`*_failed_<ora>`), salva ambiente e hash dei dati, e crea un unico `round2_results_*.tar.gz`.
- `scripts/summarize_round2.py` calcola in automatico:
  - la riproducibilità rispetto al round 1;
  - l'effetto del loop per ogni seed;
  - il rumore tra seed;
  - l'ablation;
  - K=3 vs K=2.
- `scripts/train.sh` ha la nuova opzione `SEED`. Il default resta 1337, quindi le regole del prof sono rispettate e `check_starter.py` passa.

### 2.3 File di Lorenzo aggiornati alle nuove regole
- `scripts/run_3b_experiment.sh`:
  - usa il nuovo target;
  - **controlla gli hash** dei dati;
  - usa la baseline del prof come control e allena solo il looped (`RUN_CONTROL_3B=1` per allenare anche la nostra control);
  - non scrive mai dentro `baselines/`.
- `templates/PROPOSAL.md`: nuovo target, nuova control e riga del ledger aggiornata.

### 2.4 Organizzazione della repo
- **Branch:**
  - `professor-v1.1.0` (codice del prof, intatto);
  - `main` (stabile);
  - `dev` (lavoro di tutti i giorni);
  - `exp/<nome>` (nuove idee di modello che cambiano il codice).
- **Cartella `team/`:** guida completa, istruzioni GPU, elenco delle modifiche e questo file.
- **README principale:** un banner in cima che rimanda a `team/`. Il testo del prof sotto è invariato.

### 2.5 Una correzione di metodo
Nel report di Lorenzo il −0,0142 era definito "ben oltre il rumore ±0,003–0,005", ma **quel rumore non era mai stato misurato**, e le regole del prof (`AGENTS.md`) vietano numeri non misurati. Il round 2 lo misura davvero (run 4 e 5).

---

## 3. Verifiche fatte (solo CPU, nessuna GPU)

- Conteggi dei parametri esatti per K=1, K=2, K=2 naive e K=3 (vedi tabella sopra).
- `python3 scripts/check_starter.py`: **passa**.
- I 6 test del modello looped di Lorenzo: **passano**.
- `scripts/pilot_round2.sh` è stato provato con GPU e Python finti. Controllati:
  - flag e seed passati a ogni run;
  - token del pilot (114.688.000 + 49.152.000);
  - salto delle run finite e nuovo tentativo di quelle fallite;
  - archivio finale senza file `.pt`.
- Suite completa: **47 test su 50 passano** sul PC Windows. I 3 errori sono spiegati sotto.
- **Niente è ancora girato su GPU.**

### I 3 test che falliscono su Windows: cosa sono
Sono **test del prof**, non nostri, e controllano i download e la validazione. Falliscono per limiti di Windows, non per errori nel codice:

| Test | Errore | Causa |
|---|---|---|
| `test_download_data` → `test_existing_destination_symlink_is_rejected` | `WinError 1314` | Il test crea un **link simbolico** (symlink). Su Windows serve la "modalità sviluppatore" o i permessi da amministratore. |
| `test_verify_artifacts` → `test_paths_and_record_checks_apply_even_to_unselected_entries` | `WinError 1314` | Stesso motivo: un symlink. |
| `test_evaluate_loss` → `test_full_vocabulary_loss_is_independent_of_microbatch_and_restores_state` | `WinError 32` | I controlli del test vanno a buon fine; l'errore arriva **dopo**, quando si cancella la cartella temporanea. Windows non permette di cancellare un file (`val.bin`) ancora aperto in memoria (memmap). Linux sì. |

**Sulla GPU non daranno errore.** La macchina Vast.ai è Linux (Ubuntu), dove i symlink non richiedono permessi speciali e i file aperti si possono cancellare. Infatti Lorenzo, sulla sua macchina Linux, aveva tutti i test verdi (35/35 sulla v1.0.2). In più, questi test non fanno parte del training: `pilot_round2.sh` non li esegue. Si lanciano solo a mano come controllo iniziale.
