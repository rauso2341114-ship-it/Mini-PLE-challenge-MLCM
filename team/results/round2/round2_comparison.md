| Run | Loop K | Step Cond | Tokens | Final Val CE ↓ | Δ vs Control | Perplexity ↓ | Avg tok/s | Elapsed (min) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pilot_control | 1 | — | 163,840,000 | 3.770014 | baseline | 43.381 | 76,240 | 42.9 |
| pilot_looped_cond | 2 | yes | 163,840,000 | 3.757443 | -0.0126 | 42.839 | 42,720 | 73.7 |
| pilot_looped_naive | 2 | no | 163,840,000 | 3.757023 | -0.0130 | 42.821 | 42,789 | 72.4 |
| pilot_control_s1338 | 1 | — | 163,840,000 | 3.768988 | -0.0010 | 43.336 | 76,709 | 36.7 |
| pilot_looped_cond_s1338 | 2 | yes | 163,840,000 | 3.759758 | -0.0103 | 42.938 | 43,128 | 64.6 |
| pilot_looped_cond_k3 | 3 | yes | 163,840,000 | 3.755140 | -0.0149 | 42.740 | 33,384 | 90.0 |

Saved overlay plot to runs/round2_comparison.png
