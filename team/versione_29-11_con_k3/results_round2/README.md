# Risultati del round 2 (pilot del 30/11/2026)

Sono i risultati della **versione del 29/11 con K=3**: 6 run da 1.000 step (**163.840.000 token** ciascuna, circa 1/18 del budget 3B), eseguite da Lorenzo su 1× RTX 3090 (commit `0c6ac5b`, 6 h 27 min).

I log grezzi sono in questa cartella. L'analisi estesa di Lorenzo è in [`ANALYSIS.md`](ANALYSIS.md). Questo file riassume i risultati principali; i numeri sono stati ricalcolati dai `metrics.jsonl`.

> **In breve.** Il loop migliora la CE di circa **0,009–0,013 nats** rispetto al modello del prof, su entrambi i seed. L'ablation "naive" va bene quanto la versione con step conditioning. K=3 aggiunge poco rispetto a K=2 e costa molto di più. È un'evidenza **preliminare**: pochi seed e un pilot da 164M token, non il 3B.

## 1. Risultati

CE finale di validazione (step 1.000, vocabolario completo, `val_l2.bin` congelato). **Più bassa = meglio.**

| Run | K | Step cond. | Seed | Parametri | CE finale | Δ vs control dello stesso seed | tok/s a regime | Tempo | VRAM di picco |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `pilot_control` | 1 | – | 1337 | 146.496.016 | 3,770014 | – | 78.210 | 42,9 min | 19,2 GiB |
| `pilot_looped_cond` | 2 | sì | 1337 | 147.168.336 | 3,757443 | **−0,0126** | 43.849 | 73,7 min | 5,0 GiB |
| `pilot_looped_naive` | 2 | no (ablation) | 1337 | 146.496.016 | 3,757023 | **−0,0130** | 43.913 | 72,4 min | 14,0 GiB |
| `pilot_control_s1338` | 1 | – | 1338 | 146.496.016 | 3,768988 | – | 78.299 | 36,7 min | 19,2 GiB |
| `pilot_looped_cond_s1338` | 2 | sì | 1338 | 147.168.336 | 3,759758 | **−0,0092** | 43.999 | 64,6 min | 5,0 GiB |
| `pilot_looped_cond_k3` | 3 | sì | 1337 | 147.840.656 | 3,755140 | **−0,0149** | 34.240 | 90,0 min | 5,4 GiB |

Grafico: [`round2_comparison.png`](round2_comparison.png). Tabella automatica: [`round2_summary.md`](round2_summary.md).

## 2. Cosa ci dicono

1. **Il loop aiuta, su entrambi i seed.** K=2 con conditioning guadagna −0,0126 (seed 1337) e −0,0092 (seed 1338), in media **−0,0109**. La control del round 1 è stata riprodotta: 3,770014 contro 3,770203. Il looped K=2 (seed 1337) invece differisce di +0,0014 dal round 1 (3,757443 contro 3,756036): due run uguali danno quindi piccole differenze, anche con lo stesso seed.
2. **L'ablation: naive ≈ cond.** La differenza `cond − naive` è +0,0004, cioè indistinguibile. Con i dati attuali il guadagno si ottiene **anche senza i 672.320 parametri dello step conditioning**. Il naive ha lo stesso numero di parametri del modello del prof (146.496.016).
3. **K=3 aggiunge poco.** La CE migliora di −0,0023 rispetto a K=2, ma K=3 è circa il **22% più lento** di K=2. Non sembra conveniente.
4. **Costo.** A parità di token K=2 gira al **56%** della velocità della control (circa 1,8 volte più lento) e K=3 al **44%** (circa 2,3 volte). Nella Track A è ammesso, ma va dichiarato. Stime per il 3B, a velocità costante: control ~10,7 h, K=2 ~19 h, K=3 ~24 h (senza validazioni e checkpoint).
5. **Nessun problema di stabilità.** 6 run completate su 6, `grad_norm` mediano 0,30–0,31 per tutte, nessun NaN. L'OOM del round 1 è risolto dal gradient checkpointing. In `round2_console.log` ci sono messaggi d'errore di Triton durante l'autotuning della compilazione: sono configurazioni scartate, non errori del training.

## 3. Cosa NON possiamo ancora affermare

Nell'`ANALYSIS.md` alcune frasi sono più forti dei dati. Le riporto qui corrette, perché nel report finale il prof le controllerà:

- **"Effetto 9–12 volte il rumore tra seed": troppo ottimistico.** Quel rumore (0,0010) è la differenza tra **due sole** control, e solo allo step 1.000. Agli altri step (250, 500, 750) vale 0,0043, 0,0029 e 0,0029. Anche i due looped con seed diversi differiscono di 0,0023 alla fine e fino a 0,0056 prima. Dire **"l'effetto è più grande del rumore che abbiamo misurato"** è corretto; non bisogna dare multipli precisi.
- **"Il guadagno si amplia progressivamente": vero solo per `cond` seed 1337** (−0,0034, −0,0050, −0,0112, −0,0126). Per il seed 1338 va a scendere e risalire (−0,0121, −0,0123, −0,0027, −0,0092) e per K=3 è irregolare (−0,0230, −0,0102, −0,0132, −0,0149).
- **"K=3 < K=2 < K=1, forte evidenza causale": da attenuare.** Il divario K=3 vs K=2 (0,0023) è **grande quanto** la variazione tra seed del modello looped (0,0023), e K=3 ha un solo seed e nessuna ablation naive. L'andamento è coerente, ma non dimostrato.
- **"Il 100% del miglioramento viene dalla profondità": è un'ipotesi.** Il risultato è che non si vede differenza tra naive e cond, con un solo seed per il naive.
- **Un pilot non è il 3B.** Sono 164M token su 3 miliardi: l'effetto a fine corsa può crescere o ridursi.
- **Il motivo del picco VRAM diverso (naive 14 GiB, cond 5 GiB)** non è stato verificato: l'ANALYSIS dà una spiegazione plausibile, ma nessuno l'ha misurata.

## 4. Conclusione per il 3B

- **Consigliato: K=2.** Tra naive e cond non c'è differenza misurabile. `naive` è più semplice ed è a parità esatta di parametri con la control (**scelta proposta da Lorenzo**, ragionevole).
- **Prima di spendere ~19 ore GPU** conviene una sola run in più, di circa 70 minuti: `pilot_looped_naive` con **seed 1338**. Serve per avere due seed anche per il naive, cioè per confermare la scelta del candidato.
- **K=3:** non conviene per il 3B (~5 ore in più per un guadagno non distinguibile dal rumore).
- **Attenzione:** `scripts/run_3b_experiment.sh` oggi allena la versione **cond** come candidato (`RUN_ABLATION_3B=1` aggiunge il naive, quindi due run lunghe). Per usare il naive come candidato serve una piccola modifica allo script.

## 5. Cosa c'è nella cartella

| File / cartella | Contenuto |
|---|---|
| `pilot_*/` | Una cartella per run: `metrics.jsonl`, `train.log`, `prepare.log`, `losses.png/svg`, `status` |
| `ANALYSIS.md` | Analisi completa di Lorenzo (vedi le correzioni qui sopra) |
| `round2_summary.md` | Tabella e confronti calcolati automaticamente |
| `round2_comparison.*` | Tabella e grafico comparativo |
| `round2_ledger.tsv` | Orari di inizio e fine delle run |
| `round2_console.log` | Output completo del terminale |
| `round2_env/` | GPU, driver, versioni Python/PyTorch, commit, hash dei dati del pilot |

I checkpoint `.pt` non sono caricati (1,4 GB ciascuno).
