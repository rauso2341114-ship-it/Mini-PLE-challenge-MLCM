# MiniPLE Challenge: full guide, review and roadmap

> **Update (v1.1.0, 23 Nov 2026).** This guide was first written against v1.0.2. The professor's v1.1.0 changes three things:
> - The exact 3B corpus can be downloaded with `python scripts/download_data.py`.
> - The supplied assignment baseline (`baselines/3b`) **can be our unchanged control** once the four training-stream SHA256s match `baselines/3b/data.sha256`, so we don't need an ~11 h control run.
> - The target CE is now **3.0082439556717873**.
>
> Where the text below says "run your own control" or "3.008161", read it with these changes in mind. The repo's scripts and proposal are already updated.

Sources: the course slides (`presentation/MiniPLE_Challenge.pdf`), Lorenzo's handoff report, the professor's repo `spindro/miniple-challenge` and Lorenzo's `lawrencee7/miniple-looped`. Lorenzo's commits are now replayed on top of the professor's v1.1.0 in this repo's `main`.

---

## 1. The topic in plain words

**A language model** reads text split into *tokens* (pieces of words; this course's vocabulary has 32,768). At every position it outputs a probability for each possible next token. Training means showing it billions of tokens and nudging its weights so that the real next token gets a higher probability.

**How quality is measured.** The main metric is *cross-entropy (CE)*, in nats: the average of −log(probability given to the correct next token). Lower is better. *Perplexity* = e^CE, which reads roughly as "how many tokens the model is hesitating between". 3.008 CE ≈ perplexity 20.

**The challenge.** The professor built **MiniPLE**, a 146.5M-parameter model trained from scratch on **3 billion tokens** on **one RTX 3090** (24 GB) in about 11 hours. It reaches **CE 3.008161** on a fixed validation set of 128 × 2048 tokens. A longer 50B-token run reaches 2.80. Students must run a **controlled experiment**: change **one** thing, keep everything else fixed, and measure whether it helps.

**Six tracks; you pick one primary track:**

| Track | What stays fixed | You win if… |
|---|---|---|
| **A Quality** | token budget (exactly 2,999,910,400) | lower final CE |
| B Token efficiency | target CE 3.008 | you reach it with fewer tokens |
| C Speed | target CE, one 3090 | you reach it in less wall-clock time |
| D Data mixture | model | better data improves CE/benchmarks |
| E Instruction tuning | start from the 50B model | it follows instructions |
| F Italian | start from 50B, or from scratch | Italian quality, while English is retained |

**Hard rules** (`docs/PROTOCOL.md`, `AGENTS.md`):
- Parameters must stay within **131.85M–161.15M**. Every table, expert and head counts; **shared weights count once**.
- Random initialization, seed 1337. No pretrained weights for A–D.
- Validation file, tokenizer and scoring are frozen.
- The training data is rebuilt by you, so it is not byte-identical to the professor's. That means you **must run your own unchanged control** on the same rebuilt data.
- Validate every 250 updates.
- Report the 4 benchmarks (HellaSwag, PIQA, ARC-E, ARC-C) on the full sets.
- Don't invent numbers; keep failed runs; one seed counts as "preliminary".

**Grading rubric:**
- 30% experimental validity
- 25% implementation and correctness
- 25% analysis and ablation
- 20% reproducibility

A clean negative result can still score well.

---

## 2. The repositories

### Professor's repo (the base everyone shares)
| File | What it does |
|---|---|
| `model.py` | The neural network (MiniPLE architecture). |
| `train.py` | The training loop: data loaders, curriculum, LR schedule, sampled softmax, validation, checkpoints, resume guards. |
| `muon.py` | The **Muon** optimizer for weight matrices, plus AdamW for everything else. |
| `attention_sinks.py` | Attention with a learned "sink" (lets a head attend to nothing). FlashAttention and SDPA versions. |
| `sampled_softmax.py` | Computes the loss over a subset of the vocabulary to save compute early in training. |
| `prepare_data.py` | Downloads Ultra-FineWeb (pinned revisions), tokenizes it and writes `.bin` files. Also checks that the validation stream matches the frozen one. |
| `inference.py`, `scripts/generate.py` | Text generation with a KV cache. |
| `scripts/train.sh` | The official launcher (3B defaults; prepares data if it is missing). |
| `scripts/evaluate_loss.py` | Frozen validation CE of a checkpoint. |
| `scripts/evaluate.py` | The 4 zero-shot benchmarks (lm-eval harness). |
| `scripts/check_starter.py` | CPU check that the launch contract is intact. |
| `baselines/` | Frozen validation and tokenizer, plus historical 3B/50B curves and scores (read-only). |
| `docs/` | Rules (PROTOCOL, TRACKS, DELIVERABLES, BASELINE, SETUP). |
| `templates/` | PROPOSAL.md, REPORT.md and result.json that you must fill in. |

### Lorenzo's repo (`miniple-looped`): +871 / −33 lines over the professor's
- `model.py`: adds looping (`loop_repeats`, `loop_start`, `loop_end`), `LoopStepConditioner`, and checkpointing on the repeated passes.
- `train.py`: new flags (`--loop-*`, `--target-ce`), a resume consistency check, and the Triton/CUDA-13 fix.
- `inference.py`: the KV cache now has 26 slots instead of 18.
- `scripts/train.sh`: loop environment variables; gradient checkpointing turns on automatically when K > 1.
- `scripts/install.sh`: a Triton patch for CUDA 13 drivers.
- `scripts/pilot.sh`: the 1,000-step pilot.
- `scripts/run_3b_experiment.sh`: the full 3B control and candidate runs.
- `scripts/compare_runs.py`: comparison table and plot.
- `tests/test_looped_model.py`: 6 tests (parameter count, causality, optimizer groups, checkpoint equivalence, KV cache, pilot launcher).
- `templates/PROPOSAL.md`: filled in.

**Checked by me on CPU:**
- Parameter counts are exactly as claimed: control and naive 146,496,016, conditioned K=2 147,168,336, K=3 147,840,656. All are in the band.
- The 6 looped tests pass.
- `check_starter.py` passes.
- The full suite gives 33/35. The 2 errors are in the professor's original tests and come from Windows file-locking and symlink permissions, not from the looped code.

---

## 3. What to do, with which tools, and how

**Chosen design (Lorenzo):** Track **A** primary, Track B as a secondary benefit.

**Tools:**
- Python 3.12, PyTorch 2.8 (CUDA 12.8), FlashAttention 2, Liger kernels, `torch.compile`
- A Vast.ai RTX 3090, `tmux`, git/GitHub
- Optional `lm-eval` for the benchmarks

**The pipeline the course expects:**
```
hypothesis -> CPU correctness tests -> short pilot -> full 3B control + 3B candidate (+ ablation)
           -> frozen CE + 4 benchmarks -> report (with ledger, plots, hashes, failure analysis)
```

**Exact commands, in order:**
1. `bash scripts/install.sh && source .venv/bin/activate`
2. `python3 scripts/check_starter.py && python -m unittest discover -s tests -v && python3 scripts/verify_artifacts.py --checkpoints none`
3. Pilot: `bash scripts/pilot_round2.sh` (the new one; see section 4)
4. 3B: `bash scripts/run_3b_experiment.sh` (control ~11 h, then candidate ~16–17 h). Add `RUN_ABLATION_3B=1` for the full ablation (+~16 h).
5. Scoring:
   - `python scripts/evaluate_loss.py --checkpoint runs/<run>/final_l3_mix.pt --batch-size 20 --out ...`
   - `pip install -r requirements-eval.txt && python scripts/evaluate.py --checkpoint ... --out ...` (no `--limit`)
6. Report: `templates/REPORT.md` and `templates/result.json`, plus the ledger in `PROPOSAL.md`.

---

## 4. Running on the same parameters as Lorenzo: the package

The round-2 scripts are already on this repo's `main`:
- `scripts/pilot_round2.sh` runs the pilots;
- `scripts/summarize_round2.py` builds the summary;
- `SEED` is now an option in `scripts/train.sh`.

Step-by-step instructions are in [`team/RUN_ON_GPU.md`](RUN_ON_GPU.md).

The round-2 launcher keeps the **identical pilot recipe** (1,000 steps, 163.84M tokens, same warmup, mixture, cooldown and validation grid, same data folder) and adds:

| Run | Why |
|---|---|
| control and looped_cond, seed 1337 (re-run) | Checks that round 1 reproduces on the same machine as everything else. |
| **looped_naive** (no step conditioning) | **The ablation that never finished.** It is required by the rubric. |
| control and looped_cond, seed 1338 | Measures seed noise. Without it, −0.014 cannot be called significant. |
| looped_cond **K=3** | Dose-response: more loops → lower CE? That would be strong evidence for the mechanism. |

The cost is ~7–8 GPU-hours (~$2.5–3). It produces a single `.tar.gz` of logs, plots, environment and data hashes, plus `round2_summary.md`, which computes every comparison automatically.

---

## 5. How the code works, and the ideas behind it

### 5.1 The MiniPLE forward pass (`model.py`)
1. **Token embedding:** each token ID becomes a 640-dim vector (`32768×640` = 21M params). The same matrix is reused as the output layer ("tied"), which saves 21M params.
2. **PLE (Per-Layer Embeddings, an idea from Gemma):** a large lookup table gives each token a separate 64-dim vector *for each of the 18 layers* (`32768 × 18·64` = 37.7M params). This is cheap memory: a lookup costs almost no compute. A projection of the current embedding is added to make it contextual. In each block, a GELU gate computed from the hidden state decides how much of this vector to inject (`PLEInjection`).
3. **18 blocks.** Each block is *pre-norm residual*: `x = x + Attn(norm(x)); x = x + MLP(norm(x)); x = x + PLE(x)`.
   - **Attention:** GQA with 8 query heads that share 2 key/value heads, which saves memory. QK-RMSNorm keeps it stable.
     - **Local layers (L):** see only the last 256 tokens and use **RoPE** for position.
     - **Global layers (G):** see all 2048 tokens and use **NoPE**, with no positional encoding; position is inferred from the causal mask.
     - The pattern is `GG LLLG LLLG LLLG LLLG`.
   - **Attention sink:** a learned extra logit per head, which acts as an "attend to nothing" option. It avoids attention being forced onto random tokens.
   - **MLP:** 640 → 3072 → 640 with **ReLU²**, which gives sparse, strong activations.
   - `out_proj` and `fc2` are initialised to **zero**, so every block starts as identity and the network "grows" during training.
4. **Final RMSNorm**, then logits through the tied embedding, then cross-entropy.

### 5.2 Training recipe (`train.py`, `muon.py`)
- **Batch:** 20 sequences × 2048 tokens × 4 accumulation steps = 163,840 tokens per update; 18,310 updates in total.
- **Muon:** for 2-D weight matrices it orthogonalises the momentum (5 Newton–Schulz steps). Every update then has a "uniform" size in all directions, which trains faster than Adam at this scale. Embeddings, norms and 1-D parameters use AdamW instead.
- **WSD schedule:** a short warmup, a long constant LR, then a linear decay to 0 over the last 30%. Most of the CE drop happens during this cooldown.
- **Curriculum:**
  - pure L2 web data up to 1.5B tokens;
  - then 75/12.5/12.5 L2/QA/style;
  - then 50/25/25 during the cooldown.
- **Sampled softmax:** early in training the loss covers only 10,240, then 14,336, candidate tokens out of 32,768 (cheaper). The cooldown uses the full vocabulary. This is why the *training* loss is not comparable to the *validation* CE.
- **Engineering:** bf16, FlashAttention, Liger's fused linear + CE (never materialises the 32k logits), `torch.compile`, and checkpoints with hash and resume guards.

### 5.3 Lorenzo's idea: Looped (recurrent-depth) MiniPLE
- **Intuition:** depth is the number of sequential "thinking steps" per token. Under a fixed *parameter* budget you can still add depth by **running the same layers twice**. The rules say shared weights count once.
- **Layout:**
  ```
  Prelude  blocks 0–5  (GG LLLG)         x1
  Core     blocks 6–13 (LLLG LLLG)       x K=2   <- same weights, executed twice
  Coda     blocks 14–17 (LLLG)           x1
  ```
  That gives 26 "virtual" layers from 18 unique blocks. The core is two complete `LLLG` motifs, so the local/global rhythm stays intact.
- **Step conditioning:** on the second pass each core block uses its *own* small modules (RMSNorms, QK-norms, sinks and the PLE gate) while sharing the big matrices. The block can then "know which pass it is on" and act differently: the first pass drafts, the second refines. It costs +672,320 params (+0.46%). The big PLE table is **not** duplicated (that would cost +16.8M); pass 2 reuses the same per-layer PLE vector through its own gate.
- **Ablation (naive loop):** the same 26-layer execution with everything shared, +0 params. It isolates "extra depth from reuse" from "the per-pass conditioning".
- **References:** Bae et al. 2024 (Relaxed Recursive Transformers), Geiping et al. 2025 (Recurrent Depth), Saunshi et al. 2025 (Looped Transformers).
- **Costs:**
  - ~40–44% more FLOPs per token, measured at 67% of the control's throughput;
  - more activation memory, which caused the round-1 OOM;
  - with gradient checkpointing switched on automatically for K > 1, recomputation adds some time but no change to the math.
- **Round-1 result (pilot, 164M tokens, 1 seed):** control 3.770203 vs looped 3.756036, so **−0.0142**.

### 5.4 Critical review: strengths and what's missing
**Strong points:**
- A clean single-factor design: K=1 reproduces the baseline bit-for-bit.
- Honest parameter accounting.
- Good correctness tests.
- Real infrastructure fixes (CUDA 13, OOM).
- A ready-made 3B launcher with a target-checkpoint save.

**Gaps, roughly in order of how much they cost in grading:**
1. **No ablation result.** `pilot_looped_naive` never finished (OOM). The rubric's 25% "analysis and ablation" depends on it. *→ Round-2 package.*
2. **Seed noise not measured.** The handoff says the effect is "well beyond seed noise ±0.003–0.005", but that number was never measured. `AGENTS.md` forbids invented numbers. *→ Round-2 package (seed 1338).*
3. **Compute confound.** Track A fixes tokens, not FLOPs. A reviewer will ask: "is it the loop, or just 44% more compute?" You can't fix this inside Track A, but you **must** discuss it. Report FLOPs per token and GPU-hours, and state that the method would *lose* on Track C. An optional extra diagnostic is a control trained for ~1.44× tokens on the pilot (iso-FLOP), clearly labelled as outside Track A.
4. **Pilot ≠ final.** −0.014 at 1/18 of the budget can shrink or grow at 3B. Present it as preliminary.
5. **Small proposal inconsistencies:**
   - expected VRAM "14–18 GiB" vs the measured 22.77 GiB and the OOM;
   - "pass r = 2" in the text vs `r = 1` in the code;
   - round 1 used selective checkpointing, while the current default is full checkpointing (same math, different timing): note it in the ledger.
6. **Track B caveat.** The target 3.008 comes from the professor's *historical* data. Your rebuilt-data control may not even reach it. With WSD, a crossing will almost certainly happen only during cooldown. Report the "first scheduled validation" and "not reached" honestly.
7. **Benchmarks.** `evaluate.py` and `evaluate_loss.py` load the looped config through `from_checkpoint` (versions 2 and 3 are accepted), so they should work. Still, run a `--limit 2` smoke test on a pilot checkpoint before the 3B evaluation.

### 5.5 Should the model itself be improved (a "v4")?
Lorenzo lists 4 ideas. My ranking for *this* project:

| Idea | Cost | Risk for the grade | Verdict |
|---|---|---|---|
| Per-pass learned residual scales / input-anchor injection (Geiping) | tiny, ~0 params | low | **best candidate** if round 2 shows step conditioning matters |
| LR scaling for shared blocks under Muon | trivial | low, but changes the optimizer (a second factor) | worth one pilot as a diagnostic |
| Per-pass LoRA (Bae) | +2–4M params, more code | medium | only if time allows |
| Width-reinvested (fewer, wider blocks) | changes many dimensions | high: confounds the single-factor design | avoid |

**Recommendation:** don't change the candidate before seeing round 2. The rubric rewards a clean, well-analysed experiment more than a slightly better number. If you do try a v4, pilot it against `pilot_looped_cond` with the same 2 seeds, and keep the original as the main result.

---

## 6. Roadmap

| Phase | Who | GPU | Output | Done when |
|---|---|---|---|---|
| 0. Understand + CPU checks | you | 0 | this guide; tests verified | ✔ done |
| 1. Round-2 pilot | Lorenzo (GPU account) | ~7–8 h (~$3) | `round2_results_*.tar.gz` | 6 runs finished, summary printed |
| 2. Decision | team | 0 | updated PROPOSAL ledger | the go/no-go rules below are applied |
| 2b. (optional) v4 pilot | Lorenzo | ~2.5 h per seed pair | ablation table | v4 vs cond on 2 seeds |
| 3. Full 3B runs | Lorenzo | control ~11 h + candidate ~16–17 h (~$9) | `final_l3_mix.pt` ×2, `metrics.jsonl` | both at step 18,310 |
| 3b. (optional) 3B ablation or a second seed | Lorenzo | ~11–17 h each | — | only if budget allows; otherwise say the ablation is pilot-scale |
| 4. Scoring | anyone with a GPU | ~1–2 h | CE JSON, benchmark JSON | full 15,428 examples, no `--limit` |
| 5. Report + demo | team | 0 | REPORT.md, result.json, plots, ledger, hashes | a reviewer could rerun it |

**Go/no-go after round 2:**
- **Go with K=2 cond at 3B** if both seeds show cond < control by clearly more than the control's seed noise.
- **Write the "depth, not conditioning" story** if naive ≈ cond. Consider running naive as the 3B candidate, since it has fewer params and is simpler.
- **Consider K=3 for 3B** if K=3 < K=2 clearly *and* the time is affordable (~20+ h at 3B; check memory).
- **Stop and rethink** if the effect is within noise. Still report the result: a well-explained negative result is valid.
