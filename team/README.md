# Team folder: Looped MiniPLE (Track A)

This folder holds only our own material. Everything outside `team/` is the professor's code layout, plus the code changes listed in [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md).

| File | What it is |
|---|---|
| [GUIDE_360.md](GUIDE_360.md) | The whole project explained: topic, rules, code, the looping idea, a critical review and the roadmap |
| [RUN_ON_GPU.md](RUN_ON_GPU.md) | Step-by-step instructions for the round-2 pilot on an RTX 3090 |
| [CHANGES_VS_PROFESSOR.md](CHANGES_VS_PROFESSOR.md) | Every file we touched, who changed it, and the verified parameter counts |
| [../templates/PROPOSAL.md](../templates/PROPOSAL.md) | Experiment proposal and ledger |

**Branches**
- `main`: our project, i.e. the professor's v1.1.0 plus our changes.
- `professor-v1.1.0`: the professor's code, untouched.

**Status (29 Nov 2026)**
- Round-1 pilot, 1 seed: control 3.770203 vs looped K=2 3.756036 (−0.0142).
- Round 2 (ablation, second seed, K=3) is ready to run.
- 3B runs: not started.

Results go in `team/results/` (logs and metrics only; never `.pt` files or data).
