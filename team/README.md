# Team folder: Looped MiniPLE (Track A)

This folder holds only our own material. Everything outside `team/` is the professor's code layout, plus the code changes listed in [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md).

| File | What it is |
|---|---|
| [GUIDE_360.md](GUIDE_360.md) | The whole project explained: topic, rules, code, the looping idea, a critical review and the roadmap |
| [RUN_ON_GPU.md](RUN_ON_GPU.md) | Step-by-step instructions for the round-2 pilot on an RTX 3090 |
| [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md) | Every file we touched, who changed it, and the verified parameter counts |
| [versione_29-11_con_k3/README.md](versione_29-11_con_k3/README.md) | 29/11 version (in Italian): the idea, the round-2 pilot with K=3, differences from Lorenzo's version, and the 3 Windows-only test errors |
| [versione_29-11_con_k3/results_round2/README.md](versione_29-11_con_k3/results_round2/README.md) | Main results of the Round-2 GPU pilot, with Lorenzo's complete analysis in ANALYSIS.md next to it (6/6 runs, seed noise, ablation, K=3 dose-response, 3B recommendation) |
| [versione_03-12_loop_bigram/README.md](versione_03-12_loop_bigram/README.md) | 03/12 version (in Italian, branch `exp/loop-bigram`): a hashed bigram embedding added to the looped model, how it is wired into the loop, same-seed fair comparison, expected gains and risks |
| [versione_03-12_loop_bigram/RUN_ON_GPU.md](versione_03-12_loop_bigram/RUN_ON_GPU.md) | Step-by-step GPU instructions (in Italian) for the paired bigram pilot (`scripts/pilot_bigram.sh`) |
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
- 3 Dec 2026: **bigram embedding** implemented on `exp/loop-bigram` (K=2 naive + 98,304×128 hashed bigram table = 159,160,848 params). CPU-tested only; the paired pilot (`scripts/pilot_bigram.sh`, ~6 GPU-hours) has not run yet.
- 3B run: ready to launch (recommended candidate: `K=2 naive`, `146,496,016` params, ~19 h on 1× RTX 3090).

Results go in the version folder they belong to (logs and metrics only; never `.pt` files or data).
