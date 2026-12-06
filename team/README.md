# Team folder: Looped MiniPLE (Track A)

This folder holds only our own material. Everything outside `team/` is the professor's code layout, plus the code changes listed in [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md).

| File | What it is |
|---|---|
| [GUIDE_360.md](GUIDE_360.md) | The whole project explained: topic, rules, code, the looping idea, a critical review and the roadmap |
| [RUN_ON_GPU.md](RUN_ON_GPU.md) | Step-by-step instructions for the round-2 pilot on an RTX 3090 |
| [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md) | Every file we touched, who changed it, and the verified parameter counts |
| **[run_finale_3B_K2_naive/README.md](run_finale_3B_K2_naive/README.md)** | **Final 3B run (in Italian): K=2 naive candidate, why it was chosen, what the launcher does** |
| **[run_finale_3B_K2_naive/ISTRUZIONI_RUN.md](run_finale_3B_K2_naive/ISTRUZIONI_RUN.md)** | **Step-by-step instructions (in Italian) for the final 3B run on an RTX 3090** |
| [versione_29-11_con_k3/README.md](versione_29-11_con_k3/README.md) | 29/11 version (in Italian): the idea, the round-2 pilot with K=3, differences from Lorenzo's version, and the 3 Windows-only test errors |
| [versione_29-11_con_k3/results_round2/README.md](versione_29-11_con_k3/results_round2/README.md) | Main results of the Round-2 GPU pilot, with Lorenzo's complete analysis in ANALYSIS.md next to it (6/6 runs, seed noise, ablation, K=3 dose-response, 3B recommendation) |
| [../templates/PROPOSAL.md](../templates/PROPOSAL.md) | Experiment proposal and ledger |

## Branches and how we work

```
professor-v1.1.0   the professor's code, never touched
      |
     main          stable: tested code + results we trust; changes arrive only by merging dev
      |
     dev           everyday work: all new commits (code, docs, results) go here first
      |
  exp/<name>       one branch per NEW model idea that needs code changes (e.g. exp/residual-scales)
```

- **Daily work**: `git checkout dev && git pull`, then commit and `git push`.
- **New model idea with new code**: `git checkout dev && git checkout -b exp/<name>`. Pilot it there. If it's worth keeping, open a pull request `exp/<name>` → `dev`.
- **Promote to stable**: open a pull request `dev` → `main` once the checks pass (`python3 scripts/check_starter.py` and `python -m unittest discover -s tests`).
- **Variants that are only settings don't need a branch.** That covers K=1 / K=2 / K=3, with or without step conditioning, and the seed. They are environment variables of the same code (`LOOP_REPEATS`, `LOOP_STEP_CONDITIONING`, `SEED`), so each one is a different `runs/<name>/` folder, not a branch.
- **Results**: commit logs, metrics and plots inside the matching version folder, e.g. `team/versione_29-11_con_k3/results_round2/`, on `dev`. Never commit `.pt` checkpoints or `data/`.

**Status (30 Nov 2026)**
- Round-1 pilot, 1 seed: control 3.770203 vs looped K=2 3.756036 (−0.0142).
- Round-2 pilot (6/6 runs completed on RTX 3090): control seed noise 0.0010; K=2 cond −0.0126 (seed 1337) / −0.0092 (seed 1338); K=2 naive ablation −0.0130 (0 extra params); K=3 cond −0.0149. Full analysis in [`versione_29-11_con_k3/results_round2/ANALYSIS.md`](versione_29-11_con_k3/results_round2/ANALYSIS.md).
- 6 Dec 2026: **final 3B run ready**. `scripts/run_3b_experiment.sh` now trains `K=2 naive` by default (`146,496,016` params, ~20–22 h on 1× RTX 3090), then scores it and the supplied baseline with the frozen evaluator. Instructions: [`run_finale_3B_K2_naive/ISTRUZIONI_RUN.md`](run_finale_3B_K2_naive/ISTRUZIONI_RUN.md).
- The hashed-bigram idea was set aside. Its code stays on branch `exp/loop-bigram`, is not in `dev`, and is not part of the final run.

Results go in the version folder they belong to (logs and metrics only; never `.pt` files or data).
