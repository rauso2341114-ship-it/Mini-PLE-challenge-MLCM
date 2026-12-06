# Run finale 3B: Looped MiniPLE K=2 naive

Questa cartella contiene tutto quello che serve per la **run finale** del progetto. È il training completo per la **Track A**:
- **2.999.910.400 token** (18.310 step), cioè l'intero budget, non il pilot;
- modello **Looped MiniPLE K=2 naive**;
- confronto con la baseline 3B fornita dal prof.

Le istruzioni passo passo per chi lancia la run sono in [`ISTRUZIONI_RUN.md`](ISTRUZIONI_RUN.md).

> **Stato (06/12/2026):** script pronto e controllato due volte. Il codice di training è **identico** a quello che ha già girato su GPU nel round 2 (commit `0c6ac5b`). Il launcher è stato provato a secco: interruzione prima e dopo il primo checkpoint, ripresa e valutazione finale. Un training vero del K=2 naive è stato eseguito su CPU: pochi step, ripresa da un checkpoint e valutazione con lo stimatore ufficiale. La run 3B vera **non è ancora partita**.

---

## 1. Il modello scelto e perché

**Looped MiniPLE K=2 naive.** I 18 blocchi del modello del prof restano gli stessi; i blocchi centrali 6–13 vengono eseguiti **due volte** con gli stessi pesi:

```
Prelude   blocchi 0–5    x1
Core      blocchi 6–13   x2   <- stessi pesi, due passaggi
Coda      blocchi 14–17  x1    = 26 layer "virtuali" invece di 18
```

- **"Naive"** vuol dire **senza step conditioning**: il secondo passaggio usa esattamente gli stessi moduli del primo, senza norme, sink o gate dedicati.
- **Parametri: 146.496.016**, identici al modello del prof. L'unica differenza è **quante volte** vengono usati i blocchi centrali.
- **Tutto il resto è il contratto 3B del prof, invariato:**
  - seed 1337;
  - batch da 163.840 token;
  - schedule WSD, curriculum dei dati, sampled softmax → full softmax;
  - stessi dati scaricati (gli hash vengono controllati).

**Perché naive e non la versione con step conditioning.** Lo dicono i risultati del pilot round 2 ([`../versione_29-11_con_k3/results_round2/README.md`](../versione_29-11_con_k3/results_round2/README.md)):

| Pilot (164M token, seed 1337) | CE finale | Δ vs control |
|---|---:|---:|
| Control K=1 (modello del prof) | 3,770014 | – |
| K=2 con step conditioning | 3,757443 | −0,0126 |
| **K=2 naive** | **3,757023** | **−0,0130** |
| K=3 con step conditioning | 3,755140 | −0,0149 |

- Naive e cond sono **indistinguibili** (differenza 0,0004). Il naive è più semplice e ha **esattamente** gli stessi parametri della control, quindi il confronto è più pulito: **l'unica modifica è la profondità di calcolo**.
- K=3 guadagna poco in più (0,0023, cioè quanto il rumore tra seed) e costerebbe circa 5 ore in più. Non conviene.

**L'idea del bigramma è stata messa da parte.** Il codice resta sul branch `exp/loop-bigram`, ma non entra nella run finale e non è nel branch `dev`.

---

## 2. Cosa è cambiato nella repo (06/12/2026)

| File | Modifica |
|---|---|
| `scripts/run_3b_experiment.sh` | Ora il candidato di default è **K=2 naive** (`CANDIDATE=naive`, run `runs/looped_naive_3b`). Prima era la versione con step conditioning. Si può ancora scegliere `CANDIDATE=cond`, e `RUN_ABLATION_3B=1` allena anche l'altra variante (altre ~19 ore). Le novità sono elencate sotto. |
| `team/run_finale_3B_K2_naive/` | Questa cartella: README e istruzioni. |
| `templates/PROPOSAL.md` | Annotato il cambio di piano (candidato naive) e aggiornato il ledger con i risultati del round 2, come chiede `docs/DELIVERABLES.md`. |
| `team/README.md`, `team/CHANGES_VS_PROFESSOR.md`, `README.md` | Link alla run finale e stato aggiornato. |

Le novità di `run_3b_experiment.sh`, alla fine del training:
1. **valuta il modello finale** con lo stimatore ufficiale del prof (`scripts/evaluate_loss.py`, batch 20, come la baseline). Lo fa anche con `target_checkpoint.pt`, se il modello ha raggiunto la CE del prof prima della fine (utile per la Track B);
2. **scarica il checkpoint della baseline del prof e lo valuta sulla stessa macchina con le stesse impostazioni**. `docs/PROTOCOL.md` lo consiglia, perché piccole differenze di GPU o kernel spostano la CE di pochi decimillesimi;
3. salva gli **SHA256 dei checkpoint**, l'ambiente (GPU, driver, pacchetti, commit) e il controllo degli hash dei dati;
4. crea un **unico archivio** `final_3b_results_<ora>.tar.gz` con log, metriche, grafici e valutazioni, senza i file `.pt`.

**Non è stato toccato:**
- `model.py`, `train.py`, `train.sh`, i test e i risultati dei pilot precedenti;
- nessun test è stato cancellato;
- il codice del modello è quello già verificato nei pilot.

---

## 3. Cosa aspettarsi

| | Valore |
|---|---|
| Durata | **~22 ore** su 1× RTX 3090. Il pilot naive ha impiegato 72,4 minuti per 1.000 step, validazioni comprese; la run 3B ne ha 18.310, quindi 72,4 × 18,31 ≈ 22 ore. Di solo calcolo, a ~43.900 tok/s, sono ~19 ore. |
| Costo | ~7 $ a 0,30 $/h |
| VRAM | ~14 GiB di picco (dal pilot), su 24 |
| Disco | Dati ~6 GB (~12 GB durante il download) + checkpoint ~8 GB + baseline 1,4 GB: bastano **80 GB** |
| Interruzioni | Un checkpoint `latest.pt` ogni 1.000 step (~1 ora e 10 minuti). Se la run si interrompe, rilanciando lo stesso comando **riparte da lì**. Se si ferma prima del primo checkpoint, riparte da capo da sola. Se la GPU della macchina si scollega, la cartella della run si può copiare su una nuova macchina e riprendere: vedi `ISTRUZIONI_RUN.md`, sezione 7. |

**Il numero che conta** è la CE in `runs/looped_naive_3b/validation_final.json`. Va confrontato con:
- la CE della baseline del prof valutata sulla stessa macchina (`runs/reference_3b_validation.json`);
- il valore ufficiale del prof: **3,0082439556717873**.

Più bassa è meglio. Nel pilot il loop ha guadagnato circa 0,01; sul 3B l'effetto può crescere o ridursi. Anche un risultato negativo, se ben spiegato, è valido per il corso.

**Track B (secondaria).** Se il modello scende sotto 3,0082439556717873 prima della fine, il trainer salva da solo `target_checkpoint.pt` e lo step in cui è successo. Così misuriamo anche **quanti token in meno** servono per raggiungere la qualità del prof.

---

## 4. Cosa serve per la consegna (da `docs/DELIVERABLES.md`)

Dopo la run avremo:
- `metrics.jsonl`, `train.log` e i grafici della curva di validazione: le evidenze grezze;
- `validation_final.json` (e `validation_target.json`): la valutazione ufficiale;
- `reference_3b_validation.json`: la control valutata nelle stesse condizioni;
- `checkpoints.sha256` e `final_l3_mix.pt`: il **modello da consegnare**. Il `.pt` (~1,4 GB) **non va su GitHub**: va caricato nello spazio indicato dal corso, insieme al suo SHA256;
- `final_3b_env/`: l'ambiente, per la sezione di riproducibilità del report.

Restano da fare per il report:
- l'**ablation sul 3B** (cond vs naive) solo se avanza budget GPU. Altrimenti si usa quella del pilot, dichiarandola come evidenza preliminare;
- il benchmark opzionale `scripts/evaluate.py` (HellaSwag, PIQA, ARC), promesso nella proposta. Le istruzioni sono in fondo a [`ISTRUZIONI_RUN.md`](ISTRUZIONI_RUN.md).
