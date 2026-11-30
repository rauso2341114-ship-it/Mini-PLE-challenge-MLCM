## Round-2 pilot summary (163,840,000 tokens, frozen val_l2 CE in nats)

| Run | Variant | Seed | CE@250 | CE@500 | CE@750 | CE@1000 | Final CE | Done | Avg tok/s | Wall min | Peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_control | K=1 control | 1337 | 5.3198 | 4.3613 | 3.9354 | 3.7700 | 3.770014 | yes | 76,996 | 42.9 | 19.22 |
| pilot_looped_cond | K=2 step-conditioned | 1337 | 5.3164 | 4.3563 | 3.9241 | 3.7574 | 3.757443 | yes | 43,141 | 73.7 | 4.95 |
| pilot_looped_naive | K=2 naive (ablation) | 1337 | 5.3156 | 4.3497 | 3.9245 | 3.7570 | 3.757023 | yes | 43,209 | 72.4 | 13.96 |
| pilot_control_s1338 | K=1 control | 1338 | 5.3241 | 4.3642 | 3.9325 | 3.7690 | 3.768988 | yes | 77,422 | 36.7 | 19.22 |
| pilot_looped_cond_s1338 | K=2 step-conditioned | 1338 | 5.3120 | 4.3520 | 3.9298 | 3.7598 | 3.759758 | yes | 43,526 | 64.6 | 4.95 |
| pilot_looped_cond_k3 | K=3 step-conditioned | 1337 | 5.2968 | 4.3511 | 3.9222 | 3.7551 | 3.755140 | yes | 33,710 | 90.0 | 5.35 |

## Key comparisons (negative = lower CE = better)

- Reproducibility of round 1, pilot_control: 3.770014 now vs 3.770203 before (diff -0.000189). Large diffs mean the data or software changed.
- Reproducibility of round 1, pilot_looped_cond: 3.757443 now vs 3.756036 before (diff +0.001407). Large diffs mean the data or software changed.
- Looping effect, seed 1337 (cond - control): -0.0126
- Looping effect, seed 1338 (cond - control): -0.0092
- Mean looping effect over 2 seeds: -0.0109
- Seed noise of the control (1338 - 1337): -0.0010  -> an effect is only convincing if clearly larger than |0.0010|
- Naive loop vs control (naive - control): -0.0130
- Value of step conditioning (cond - naive): +0.0004  (the ablation: is the gain from the extra depth itself or from the per-pass modules?)
- Dose-response K=3 vs K=2 (k3 - cond): -0.0023

One pilot seed pair is preliminary evidence, not a final result (docs/PROTOCOL.md).
