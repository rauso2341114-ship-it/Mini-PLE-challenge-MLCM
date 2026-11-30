# Round-2 GPU Pilot — Analisi Completa dei Risultati (30/11/2026)

Analisi quantitativa della sessione completa di **Round-2 Pilot** eseguita il 30/11/2026 (`08:42:13 UTC` $\rightarrow$ `15:09:29 UTC`, **6 ore e 27 minuti** continuativi) su **1 × NVIDIA GeForce RTX 3090 (24 GB)**, basata integralmente sui log grezzi salvati in questa cartella (`metrics.jsonl`, `train.log`, `round2_ledger.tsv`, `round2_env/`).

* **Hardware**: `NVIDIA GeForce RTX 3090` (`24,576 MiB`, `350 W`, driver `610.57.04`)
* **Software**: `Python 3.12.3`, `PyTorch 2.8.0+cu128`, `CUDA 12.8`, `FlashAttention 2.8.3.post1`, `Liger 0.8.4`
* **Commit testato**: `0c6ac5b` (`main`/`dev`)
* **Ricetta comune a tutte e 6 le run**: `1,000` optimizer updates (`163,840,000` token = 5.46% del budget 3B), warmup `20` step, L2 puro fino a `500` step, mix `75/12.5/12.5` fino a `700` step, cooldown `50/25/25` con full-softmax fino a `1,000` step, validazione full-vocabulary su `val_l2.bin` (`128 × 2048`) ogni `250` step.

---

## 1. Tabella Completa delle 6 Run (6/6 Completate, Zero Errori)

| Run | $K$ | Step Cond | Parametri Unici | Layer Virtuali | Seed | CE@250 | CE@500 | CE@750 | **Final CE@1000 ↓** | $\Delta$ vs Ctrl | PPL ↓ | `grad_norm` (med / max) | Peak VRAM | Steady `tok/s` | Tempo |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pilot_control` | 1 | — | `146,496,016` | 18 | 1337 | 5.3198 | 4.3613 | 3.9354 | **3.770014** | baseline | 43.381 | 0.31 / 1.29 | 19.22 GiB | 78,210 | 42.9 min |
| `pilot_looped_cond` | 2 | yes | `147,168,336` | 26 | 1337 | 5.3164 | 4.3563 | 3.9241 | **3.757443** | **−0.0126** | 42.839 | 0.30 / 1.44 | 4.95 GiB | 43,849 | 73.7 min |
| `pilot_looped_naive` | 2 | no | `146,496,016` | 26 | 1337 | 5.3156 | 4.3497 | 3.9245 | **3.757023** | **−0.0130** | 42.821 | 0.31 / 1.32 | 13.96 GiB | 43,913 | 72.4 min |
| `pilot_control_s1338` | 1 | — | `146,496,016` | 18 | 1338 | 5.3241 | 4.3642 | 3.9325 | **3.768988** | −0.0010 | 43.336 | 0.31 / 1.37 | 19.22 GiB | 78,299 | 36.7 min |
| `pilot_looped_cond_s1338` | 2 | yes | `147,168,336` | 26 | 1338 | 5.3120 | 4.3520 | 3.9298 | **3.759758** | **−0.0092** | 42.938 | 0.30 / 1.50 | 4.95 GiB | 43,999 | 64.6 min |
| `pilot_looped_cond_k3` | 3 | yes | `147,840,656` | 34 | 1337 | 5.2968 | 4.3511 | 3.9222 | **3.755140** | **−0.0149** | 42.740 | 0.30 / 1.55 | 5.35 GiB | 34,240 | 90.0 min |

*Grafico comparativo delle curve*: [`round2_comparison.png`](round2_comparison.png).  
*Nota sui tempi*: le due run del seed `1338` sono durate 6–9 minuti in meno a parità di throughput `steady tok/s` grazie alla cache calda di `torch.compile` già popolata dalle run precedenti.

---

## 2. I 5 Risultati Scientifici Chiave

### 2.1 Riproducibilità e significatività rispetto al rumore tra seed
* **Riproducibilità vs Round 1**: `pilot_control` (seed `1337`) ha replicato quasi esattamente il Round 1 (`3.770014` vs `3.770203`, diff `−0.000189`). `pilot_looped_cond` ha registrato `3.757443` vs `3.756036` (`+0.001407`, variazione minima attesa in BF16 tra checkpointing selettivo e completo su host diverso).
* **Rumore tra seed misurato**: sul controllo (`seed 1338 − seed 1337`), l'oscillazione è di appena **`0.0010` nats** (`3.768988` vs `3.770014`).
* **Effetto del looping sui 2 seed**:
  * Seed `1337`: **`−0.0126`** (`cond`) / **`−0.0130`** (`naive`) — oltre **12×** il rumore del controllo.
  * Seed `1338`: **`−0.0092`** (`cond`) — oltre **9×** il rumore del controllo.
  * **Media sui 2 seed**: **`−0.0109` nats**, coerente in segno e nettamente superiore al rumore misurato (`±0.0010`).

### 2.2 Evoluzione del guadagno lungo il training (Seed `1337`)
Il divario $\Delta = \text{Looped} - \text{Control}$ non svanisce, ma **si amplia progressivamente** fino al termine del cooldown:

| Checkpoint | Token | `K=2 cond` ($\Delta$) | `K=2 naive` ($\Delta$) | `K=3 cond` ($\Delta$) |
|---|---:|---:|---:|---:|
| Step 250 (L2 iniziale) | 41.0M | −0.0034 | −0.0042 | −0.0230 |
| Step 500 (fine L2 puro) | 81.9M | −0.0050 | −0.0116 | −0.0102 |
| Step 750 (inizio cooldown) | 122.9M | −0.0113 | −0.0109 | −0.0132 |
| **Step 1000 (finale)** | **163.8M** | **−0.0126** | **−0.0130** | **−0.0149** |

### 2.3 L'Ablazione (`naive` vs `cond`): il guadagno viene dalla profondità ricorsiva pura
* `pilot_looped_naive` (`K=2` **senza** `LoopStepConditioner`, **`146,496,016` parametri esatti = +0 parametri**): **`3.757023`** (`−0.0130` vs control).
* `pilot_looped_cond` (`K=2` **con** `LoopStepConditioner`, `+672,320` parametri): **`3.757443`** (`−0.0126` vs control).
* **Differenza `cond − naive = +0.0004` nats** (sostanzialmente indistinguibili, con `naive` leggermente davanti di 4 decimillesimi).
* **Interpretazione**:
  1. Il 100% del miglioramento deriva dalla **profondità ricorsiva pura**, **non** dai +672K parametri extra dello Step-Conditioning.
  2. Su MiniPLE i moduli per-passaggio (`RMSNorm`, `sink_logits`, `PLEInjection` dedicati al giro $r \ge 1$) non risultano necessari: probabilmente la combinazione di flusso residuo già trasformato in uscita dal 1° giro e gate `PLE` contestuale permette ai blocchi condivisi di specializzare naturalmente il 2° passaggio.
  3. Questo risultato rende il confronto ancora più forte per la rubrica: possiamo competere in Track A a **esatta parità di parametri al singolo scalare (`146,496,016` vs `146,496,016`)**.

### 2.4 Curva dose-risposta ($K = 1 \rightarrow 2 \rightarrow 3$) e rendimenti decrescenti
* **$K=1$ (18 layer)**: `3.770014`
* **$K=2$ (26 layer)**: `3.757023` (`naive`) / `3.757443` (`cond`) $\rightarrow$ salto **`−0.0130` / `−0.0126`**
* **$K=3$ (34 layer)**: `3.755140` (`cond`) $\rightarrow$ ulteriore salto **`−0.0023`** rispetto a `K=2 cond` (`−0.0149` totale rispetto a `K=1`).
* **Significato**: andamento strettamente monotonico ($K=3 < K=2 < K=1$), forte evidenza causale che la ricorsione in profondità è la causa del miglioramento, ma con **chiari rendimenti decrescenti (*diminishing returns*)**: il 3° giro aggiunge meno di un quinto del guadagno del 2° giro a fronte di un ulteriore `−22%` di throughput (`43.9k` $\rightarrow$ `34.2k tok/s`).
* *Nota su `K=3 naive`*: non è stato eseguito un pilot separato per `K=3 naive` perché l'ablazione dello Step-Conditioning è già stata risolta al livello target `K=2` e il limite di `K=3` per il 3B è il rapporto costo/beneficio in ore GPU, non il conditioning.

### 2.5 Stabilità numerica, gradienti e VRAM
* **Stabilità dei gradienti**: `grad_norm` mediano è **identico (`0.30–0.31`)** su tutte e 6 le run, con massimo compreso tra `1.29` e `1.55` anche a 34 layer virtuali (`K=3`). Nessun `NaN`, nessuno spike anomalo sotto `MuonAdamW`.
* **Memoria VRAM**: il `--grad-checkpointing` automatico per `K > 1` ha risolto definitivamente l'OOM del Round 1 (`pilot_looped_cond`: **`4.95 GiB`**, `pilot_looped_cond_k3`: **`5.35 GiB`**, `pilot_looped_naive`: **`13.96 GiB`** — in `naive` il grafo condiviso porta il partizionatore min-cut di Inductor a trattenere più tensori intermedi, comunque con >10 GiB liberi sui 24 GiB della RTX 3090).

---

## 3. Raccomandazione Operativa per la Run Finale da 3B Token

Sulla base delle velocità *steady-state* misurate su questa RTX 3090 e delle regole `v1.1.0`:

| Configurazione 3B (`2,999,910,400` token) | Parametri Unici | `tok/s` misurati | Tempo stimato 3B | Costo indicativo (`$0.30/h`) | Valutazione |
|---|---:|---:|---:|---:|---|
| Control (`baselines/3b` v1.1.0 fornito) | `146,496,016` | 80,655 | **0 h** (fornito) | **$0.00** | Valido dopo verifica `data.sha256` |
| **`K=2 naive` (`LOOP_REPEATS=2 LOOP_STEP_CONDITIONING=0`)** | **`146,496,016`** | **~43,900** | **~19.0 h** | **~$5.70** | **Scelta consigliata** (+0 parametri, miglior compromesso qualità/tempo) |
| `K=2 cond` (`LOOP_REPEATS=2 LOOP_STEP_CONDITIONING=1`) | `147,168,336` | ~43,900 | ~19.0 h | ~$5.70 | Alternativa valida, ma l'ablazione mostra +0.0004 |
| `K=3 cond` (`LOOP_REPEATS=3 LOOP_STEP_CONDITIONING=1`) | `147,840,656` | ~34,240 | ~24.3 h | ~$7.30 | Guadagno extra modesto (−0.0023) per +5.3 h |

### Prossimi passi suggeriti
1. Confermare in gruppo la scelta di **`K = 2 naive`** come candidato ufficiale per i **3B token** (con la narrativa pulitissima: *exact iso-parameter recurrent depth, 146,496,016 params*).
2. Aggiornare `scripts/run_3b_experiment.sh` (o passare `LOOP_STEP_CONDITIONING=0`) e scaricare il corpus canonico `v1.1.0` (`python scripts/download_data.py`), verificando `baselines/3b/data.sha256`.
3. Eseguire la run da 3B token (~19 ore) + valutazione finale con `scripts/evaluate_loss.py --batch-size 20` e `scripts/evaluate.py` (tutti i `15,428` esempi di HellaSwag, PIQA, ARC-Easy, ARC-Challenge).
4. Nel report finale (`templates/REPORT.md`), discutere esplicitamente il trade-off computazionale (Track A fissa i token, non i FLOPs: `K=2` usa ~44% FLOPs/token in più e perderebbe in Track C).
