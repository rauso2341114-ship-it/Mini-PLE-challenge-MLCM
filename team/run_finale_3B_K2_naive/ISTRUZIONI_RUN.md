# Istruzioni: run finale 3B con K=2 naive

Una sola run lunga, circa **22 ore** su 1× RTX 3090, per circa **7 $**. Il perché della scelta è spiegato in [`README.md`](README.md).

Il codice è sul branch **`dev`**.

---

## 1. Noleggiare la macchina

- Vast.ai, **1× RTX 3090**, **On-Demand**. Non "Interruptible": una run da 22 ore verrebbe interrotta.
- Max CUDA ≥ 12.8, Ubuntu 24.04 / Python 3.12: la stessa configurazione dei pilot.
- **Almeno 80 GB di disco.**
- Meglio una macchina con buona affidabilità e rete veloce: il download dei dati è di circa 6 GB.

## 2. Clonare e installare

```bash
git clone -b dev https://github.com/rauso2341114-ship-it/Mini-PLE-challenge-MLCM.git
cd Mini-PLE-challenge-MLCM
git log -1 --oneline                      # annotare il commit: va nel report
bash scripts/install.sh
source .venv/bin/activate
python3 scripts/check_starter.py
python -m unittest discover -s tests -v   # su Linux devono passare tutti
python3 scripts/verify_artifacts.py --checkpoints none
```

Se un test fallisce, **fermarsi** e mandare l'output.

## 3. Scaricare e controllare i dati del 3B

```bash
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

L'ultimo comando deve stampare **`OK` per ogni file**. Servono esattamente questi dati perché la baseline del prof valga come control. Comunque lo script della run ricontrolla gli hash e si ferma se non coincidono.

## 4. Lanciare la run (dentro tmux)

Vast apre già una sessione tmux; se non c'è, usare `tmux new -s finale`.

```bash
bash scripts/run_3b_experiment.sh 2>&1 | tee -a final_3b_console.log
```

**Non servono variabili d'ambiente**: i default sono già quelli giusti (K=2 naive, seed 1337, 2.999.910.400 token, target CE 3,0082439556717873).

## 5. Controlli nei primi minuti

```bash
grep -E "trainable parameters|looped depth" runs/looped_naive_3b/train.log
tail -n 3 runs/looped_naive_3b/train.log
```

Deve comparire:
- `trainable parameters: 146,496,016 (146.496M)`;
- `looped depth: 18 unique blocks -> 26 virtual layers (blocks [6:14) x 2, step_conditioning=False)`;
- righe come `step   10/18310 | ... | ~44,000 tok/s | peak ~14 GiB`.

Il totale deve essere **18310** step, non 1000. Con `/1000` è partito il pilot per errore: fermarsi.

## 6. Monitoraggio

```bash
tail -f runs/looped_naive_3b/train.log                 # Ctrl+C per uscire, la run continua
grep "validation L2 loss" runs/looped_naive_3b/train.log | tail -n 5
cat runs/looped_naive_3b/status
nvidia-smi
```

- Ci si può scollegare tranquillamente: la run continua dentro tmux. Per tornarci: `tmux attach`.
- Una validazione ogni 250 step (circa ogni 17 minuti). La CE deve scendere più o meno come quella del prof: in `baselines/3b/metrics.jsonl` si trovano i suoi valori agli stessi step.

## 7. Se la run si interrompe

Disconnessione della macchina, riavvio, errore: **rilanciare lo stesso comando del passo 4**.

```bash
bash scripts/run_3b_experiment.sh 2>&1 | tee -a final_3b_console.log
```

Lo script trova `runs/looped_naive_3b/latest.pt` (salvato ogni 1.000 step) e **riprende da lì** con lo stesso stato di dati, ottimizzatore e generatore casuale. Si perde al massimo circa 1 ora e 10 minuti.

Se la run si è fermata **prima del primo checkpoint** (prima dello step 1.000), non c'è niente da cui riprendere. Lo script sposta il tentativo in `runs/looped_naive_3b_failed_<ora>`, da conservare per il ledger, e riparte da capo da solo.

Se lo script risponde `A training job is still running`, la run **è ancora attiva**: non va rilanciata. Controllare con `tmux ls` e `nvidia-smi`.

**Non cancellare la cartella `runs/looped_naive_3b`.** Se la stessa interruzione si ripete, mandare la fine di `train.log`.

### Se la GPU della macchina si scollega

È successo a Lorenzo il 05/12. I sintomi sono `nvidia-smi` che dà errore, oppure `RuntimeError: FlashAttention-2 requires CUDA in this repo` quando si rilancia. Su quella macchina non si può più continuare, ma **il lavoro fatto non è perso**, purché si salvi la cartella prima di distruggere l'istanza:

1. **Non fare Destroy.** Copiare la cartella della run sul proprio PC: Vast mostra il comando `scp`/ssh nella scheda dell'istanza. Per esempio:
   ```bash
   scp -P <porta> -r root@<ip>:Mini-PLE-challenge-MLCM/runs/looped_naive_3b ./looped_naive_3b
   ```
   Il percorso va adattato: sulla macchina, `pwd` dentro la cartella della repo mostra dove si trova. Il file indispensabile è `latest.pt` (~1,5 GB); servono anche `metrics.jsonl` e `train.log`.
2. Noleggiare una nuova macchina e rifare i passi 2 e 3 (clone, installazione, download dei dati). Poi ricaricare la cartella in `runs/looped_naive_3b/`.
3. Rilanciare il comando del passo 4: riprende da `latest.pt`. I dati scaricati sono identici, quindi il controllo che i dati siano gli stessi (`data fingerprint`) passa.
4. Nel ledger annotare il cambio di macchina (GPU, ora, step). È una deviazione da dichiarare nel report.

Una nota per il report: dopo una ripresa, nel log compaiono di nuovo gli step tra l'ultimo checkpoint e l'interruzione. Va annotato (orario e step) nel ledger.

## 8. Alla fine (automatico)

Quando il training finisce, lo script da solo:
1. valuta `final_l3_mix.pt` con lo stimatore ufficiale e scrive `runs/looped_naive_3b/validation_final.json`. Se il target è stato raggiunto prima, valuta anche `target_checkpoint.pt` e scrive `validation_target.json`;
2. scarica la baseline del prof e la valuta nello stesso modo, scrivendo `runs/reference_3b_validation.json`;
3. salva gli SHA256 dei checkpoint e l'ambiente;
4. stampa il nome dell'archivio `final_3b_results_<ora>.tar.gz`.

Se uno di questi passi fallisce, rilanciare lo script: non rifà il training e salta le valutazioni già fatte.

Il risultato in breve:
```bash
python - <<'EOF'
import json
c = json.load(open("runs/looped_naive_3b/validation_final.json"))["loss"]
try:
    r = json.load(open("runs/reference_3b_validation.json"))["loss"]
except FileNotFoundError:
    r = 3.0082439556717873
print(f"K=2 naive: {c:.6f} | baseline prof: {r:.6f} | differenza: {c - r:+.6f} (negativo = meglio)")
EOF
```

## 9. Opzionale, se c'è tempo: benchmark zero-shot

Non ne abbiamo misurato la durata; va fatto prima di distruggere la macchina.

```bash
python -m pip install -r requirements-eval.txt
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint runs/looped_naive_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/looped_naive_3b/evaluation.json
```

## 10. Salvare tutto PRIMA di distruggere la macchina

1. **Scaricare:**
   - l'archivio `final_3b_results_<ora>.tar.gz`;
   - `final_3b_console.log`;
   - **il modello** `runs/looped_naive_3b/final_l3_mix.pt` (~1,4 GB), più `target_checkpoint.pt` se esiste, e `checkpoints.sha256`.

   Il modello va consegnato, ma **non su GitHub**: va caricato su Google Drive o nello spazio indicato dal corso.
2. **Caricare i risultati nella repo**, sul branch `dev`:
   ```bash
   mkdir -p team/run_finale_3B_K2_naive/results
   tar -xzf final_3b_results_*.tar.gz -C team/run_finale_3B_K2_naive/results --strip-components=1
   cp final_3b_console.log team/run_finale_3B_K2_naive/results/
   [ -f runs/looped_naive_3b/evaluation.json ] && cp runs/looped_naive_3b/evaluation.json team/run_finale_3B_K2_naive/results/looped_naive_3b/
   git add team/run_finale_3B_K2_naive/results
   git commit -m "Final 3B run results: K=2 naive"
   git push origin dev
   ```
   **Mai fare il commit di file `.pt` o della cartella `data/`.**
3. Solo dopo: **Destroy** dell'istanza. Stop non basta, perché il disco continua a costare.

## Problemi possibili

| Sintomo | Cosa fare |
|---|---|
| `Data hashes do not match` | I dati non sono quelli canonici. Rifare il passo 3. Non usare `RUN_CONTROL_3B=1` senza accordarsi: costa altre ~11 ore. |
| `A job already owns runs/looped_naive_3b` | C'è già un training attivo. Controllare con `nvidia-smi` e `tmux ls` prima di rilanciare. |
| `Waiting for GPU` nel `job.log` | Un altro processo usa la GPU. Trovarlo con `nvidia-smi`. |
| OOM | Improbabile, perché il pilot usava 14 GiB su 24. Rilanciare: riprende dall'ultimo checkpoint. Se si ripete, mandare il log. |
| Disco pieno | Liberare spazio, ad esempio con i file temporanei del download se sono rimasti (`du -sh *` per trovarli), poi rilanciare. **Non cancellare** `data/ultrafineweb_3b`. |
| Errori Triton durante la compilazione all'inizio | Sono configurazioni scartate dall'autotuning, come nei pilot, e non sono un problema. |
