# Pilot bigrammi: istruzioni per la run su RTX 3090

**Obiettivo.** Misurare quanto migliora il modello looped (K=2 naive) se gli aggiungiamo la tabella dei bigrammi. Ogni confronto è **a coppie**: stesso seed, stessa macchina e stessi dati; l'unica differenza è la tabella. La spiegazione dell'idea è in [`README.md`](README.md).

**Ricetta.** È identica ai pilot precedenti:
- 1.000 step, 163.840.000 token;
- warmup 20, L2 500, mix 200, cooldown 300;
- validazione ogni 250 step.

Non sono i 3 miliardi: nel log deve comparire `step .../1000`.

## Le run, in ordine di priorità

| # | Run | Bigramma | Seed | Parametri | Tempo stimato |
|---|---|---|---|---:|---:|
| 1 | `pilot_loop_naive` | no | 1337 | 146.496.016 | ~70 min |
| 2 | `pilot_loop_naive_bigram` | sì (98.304×128) | 1337 | 159.160.848 | ~70 min |
| 3 | `pilot_loop_naive_s1338` | no | 1338 | 146.496.016 | ~70 min |
| 4 | `pilot_loop_naive_bigram_s1338` | sì | 1338 | 159.160.848 | ~70 min |
| 5 | `pilot_loop_naive_unigram` | unigram (32.768×384) | 1337 | 159.324.688 | ~70 min |
| 6–7 | `pilot_control`, `pilot_control_bigram` | no / sì | 1337 | 146.496.016 / 159.160.848 | ~45 min ciascuna, **solo con `INCLUDE_K1=1`** |

**Totale:** circa **6–6,5 ore GPU** per le run 1–5, più la preparazione dei dati del pilot. A circa 0,30 $/h sono circa **2 $**.

Opzioni per ridurre il piano:
- `INCLUDE_SEEDS=0` salta le run 3–4;
- `INCLUDE_UNIGRAM=0` salta la run 5.

Il minimo indispensabile sono le run 1–2 (circa 2,5 ore), ma con un solo seed il risultato è debole.

## Passi

1. **Noleggiare la stessa macchina dei round precedenti:**
   - Vast.ai, 1× RTX 3090, On-Demand;
   - Max CUDA ≥ 12.8, Ubuntu 24.04 / Python 3.12;
   - **almeno 80 GB di disco** (ogni run scrive fino a ~4 GB di file `.pt`).

2. **Clonare il branch giusto e installare.** Attenzione: il codice è sul branch **`exp/loop-bigram`**, non su `main` né su `dev`.
   ```bash
   git clone -b exp/loop-bigram https://github.com/rauso2341114-ship-it/Mini-PLE-challenge-MLCM.git
   cd Mini-PLE-challenge-MLCM
   git log -1 --oneline                 # deve mostrare l'ultimo commit di exp/loop-bigram
   bash scripts/install.sh              # include la correzione di Lorenzo per Triton con CUDA 13
   source .venv/bin/activate
   python3 scripts/check_starter.py
   python -m unittest discover -s tests -v      # su Linux devono passare tutti
   python3 scripts/verify_artifacts.py --checkpoints none
   ```
   Tra i test c'è `test_bigram.py`. Se qualcosa fallisce, **fermarsi** e mandare l'output.

3. **Lanciare dentro tmux.** Vast ne apre già uno, quindi non serve aprirne un altro.
   ```bash
   bash scripts/pilot_bigram.sh 2>&1 | tee bigram_console.log
   ```
   La prima run costruisce da sola `data/pilot_164m`: è la stessa preparazione dei round precedenti, su CPU e rete, e richiede un po' di tempo. Poi parte il training.

4. **Controlli all'inizio della run 2** (`pilot_loop_naive_bigram`). Nel log devono comparire queste righe:
   ```bash
   grep -E "trainable parameters|bigram embedding|looped depth" runs/pilot_loop_naive_bigram/train.log
   ```
   - `trainable parameters: 159,160,848`
   - `bigram embedding: mode=bigram, 98,304 x 128 + projection to d_model (12,664,832 params)`
   - `looped depth: 18 unique blocks -> 26 virtual layers ... step_conditioning=False`

   I **tok/s** devono essere quasi uguali a quelli della run 1 (~44.000). Se sono molto più bassi, segnalarlo.

5. **Monitoraggio:**
   ```bash
   tail -f runs/pilot_*/train.log
   cat runs/bigram_ledger.tsv
   ```

6. **Se si interrompe** (disconnessione, OOM o altro), basta rilanciare lo stesso comando del passo 3:
   - le run finite vengono saltate;
   - quella interrotta viene spostata in `*_failed_<ora>` e rifatta da capo.

7. **Alla fine:**
   - scaricare il file che lo script stampa, `bigram_results_<ora>.tar.gz` (log, metriche, grafici, ambiente e hash dei dati; niente `.pt`);
   - scaricare anche `bigram_console.log`;
   - poi fare **Destroy** dell'istanza. Non basta Stop, che continua a far pagare il disco.

## Cosa rimandare

Si può fare in due modi.

**a)** Mandare in chat:
- `bigram_results_*.tar.gz`;
- `bigram_console.log`;
- eventuali traceback di errore, come testo.

**b)** Fare il commit direttamente nella repo, sul branch **`exp/loop-bigram`**:
```bash
mkdir -p team/versione_03-12_loop_bigram/results_bigram
tar -xzf bigram_results_*.tar.gz -C team/versione_03-12_loop_bigram/results_bigram --strip-components=1
cp bigram_console.log team/versione_03-12_loop_bigram/results_bigram/
git add team/versione_03-12_loop_bigram/results_bigram
git commit -m "Bigram pilot results"
git push origin exp/loop-bigram
```
**Mai fare il commit di file `.pt` o della cartella `data/`.** Il `tar` li esclude già.

## Possibili problemi

| Sintomo | Cosa fare |
|---|---|
| Errore di `torch.compile` solo nelle run con bigramma | Mandare il traceback. Il codice nuovo non è stato provato con il compilatore su GPU (vedi README, sezione 3.5). Lo script passa comunque alla run successiva. |
| OOM | Improbabile: la tabella aggiunge circa 200 MB, e il K=2 naive usava 14 GiB su 24. Rilanciare e mandare il log. |
| `A job already owns runs/...` | C'è già un training attivo su quella cartella. Controllare con `nvidia-smi` prima di rilanciare. |
| Una run finisce come `failed(...)` nel ledger | Rilanciare lo script: rifà solo quella. Se fallisce di nuovo, mandare la fine di `train.log`. |
