# Pilot `exp/loop-bigram` — Report Sessione GPU del 05/12/2026

Resoconto tecnico del primo test su GPU (`1 × NVIDIA RTX 3090`, Vast.ai) del branch **`exp/loop-bigram`** (modello `K=2 naive` + tabella di bigrammi hashata `98,304 × 128`, `159,160,848` parametri), contenente il bug di compilazione individuato e risolto, l'interruzione hardware dell'host Vast.ai e i dati parziali raccolti fino allo step 500.

---

## 1. Bug Trovato e Risolto (`muon.py`, commit `a6d12ba`)

* **Errore al primo avvio su GPU**:
  ```text
  torch._dynamo.exc.FailOnRecompileLimitHit: recompile_limit reached with one_graph=True
  ```
  all'interno di `muon.py:step` (`self._update_bucket`, compilato con `torch.compile(..., fullgraph=True, dynamic=False)`).
* **Causa esatta**:
  * Il modello base (`MiniPLE` senza bigrammi) ha esattamente **8 forme distinte di matrici 2D** nei bucket di `MuonAdamW`, saturando al limite esatto il valore di default di PyTorch (`torch._dynamo.config.cache_size_limit = 8`).
  * L'aggiunta della proiezione lineare `bigram_proj` (`128 → 640` in modalità `bigram`, oppure `384 → 640` in modalità `unigram`) ha introdotto la **9ª forma distinta**, facendo scattare `FailOnRecompileLimitHit` allo step 1 su CUDA (non rilevabile nei test CPU perché `compile_ns` è abilitato solo su CUDA).
* **Fix definitivo (committato e verificato in `a6d12ba`)**:
  * In `muon.py`, `MuonAdamW.__init__` ora costruisce `self._buckets` prima di compilare `_update_bucket` e, quando `compile_ns=True`, alza automaticamente `torch._dynamo.config.cache_size_limit` a `max(cache_size_limit, len(self._buckets) + 8)`.
  * Verificato sia con un test compilato a 9 bucket (`compile_ns=True`) sia con tutti i 10 test di `tests/test_bigram.py` + `scripts/check_starter.py`, e confermato su GPU RTX 3090.

---

## 2. Esecuzione su RTX 3090 e Interruzione Hardware dell'Host

* Dopo il `git pull` del fix `a6d12ba`, **`pilot_loop_naive_bigram`** (seed `1337`, `159,160,848` parametri, `K=2 naive + bigram 98,304×128`) ha superato regolarmente lo step 1 e ha girato stabilmente per **38.2 minuti** fino oltre lo **step 500** (`81,920,000` token):
  * **Throughput medio**: `42,130 tok/s` *(rispetto a `43,913 tok/s` del `K=2 naive` nel Round 2: ~4% più lento)*.
  * **Picco VRAM**: `14.25 GiB` *(rispetto a `13.96 GiB` del `K=2 naive`: +0.29 GiB, ben entro i 24 GB)*.
* Tra lo step 500 e lo step 600 **la GPU dell'host Vast.ai si è scollegata a livello hardware**, causando l'interruzione della run e il fallimento immediato della run successiva (`pilot_loop_naive_unigram`) e del tentativo di resume da `mix_start.pt` con:
  ```text
  RuntimeError: FlashAttention-2 requires CUDA in this repo
  ```
  (PyTorch non rilevava più alcun dispositivo CUDA attivo). L'istanza difettosa è stata quindi distrutta.

---

## 3. Risultati Parziali Raccolti fino allo Step 500 (Seed `1337`)

Confronto diretto sulla stessa ricetta di pilot (`163,840,000` token pianificati, validazione congelata `val_l2.bin` ogni `250` step, `seed = 1337`) tra il `K=2 naive` del Round 2 e il `K=2 naive + bigram` di oggi:

| Modello (seed `1337`) | Parametri | CE @ 250 step (`41.0M` tok) | CE @ 500 step (`81.9M` tok) | Avg `tok/s` | Peak VRAM | Stato |
|---|---:|---:|---:|---:|---:|---|
| **`K=2 naive` (Round 2)** | `146,496,016` | **`5.3156`** | **`4.3497`** | `43,913` | `13.96 GiB` | Completo (`Final CE = 3.757023`) |
| **`K=2 naive + bigram` (05/12)** | `159,160,848` | `5.3191` (`+0.0035`) | `4.3536` (`+0.0039`) | `42,130` | `14.25 GiB` | Interrotto >500 (GPU host persa) |

---

## 4. Osservazioni e Prossima Decisione per il Gruppo

1. **Stato del codice**: il branch `exp/loop-bigram` (dal commit `a6d12ba` in poi) è **tecnicamente funzionante e validato anche su GPU RTX 3090** (nessun OOM, nessun errore di `torch.compile` o `MuonAdamW`).
2. **Segnale preliminare sulla qualità**: nella prima metà del pilot (`0–500` step) — proprio la fase iniziale di puro testo web `L2` in cui una tabella di bigrammi dovrebbe accelerare di più l'apprendimento delle statistiche locali — **`K=2 naive + bigram` era leggermente indietro (`+0.0035` @250 e `+0.0039` @500)** rispetto al `K=2 naive` puro (`146.5M` parametri), probabilmente a causa della sovrapposizione con la grande tabella `PLE` (`37.7M` parametri) già presente in MiniPLE.
3. **Opzioni per il team**:
   * **Opzione 1**: ripetere il pilot completo (`bigram` + `unigram`, ~2h 20m, ~\$0.75) su un host Vast.ai sano per verificare se nel cooldown (`700–1000` step) i bigrammi recuperano e battono `3.7570`.
   * **Opzione 2**: archiviare i bigrammi come tentativo preliminare documentato nel ledger e investire direttamente il budget GPU nella **run finale da 3B token con `K=2 naive` (`146,496,016` parametri, ~19h)** + valutazione completa sui 4 benchmark zero-shot.
