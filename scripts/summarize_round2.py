"""Summarize the round-2 pilot: reproducibility, seed noise, ablation, and K=3 dose-response.

Standard library only. Reads runs/<name>/metrics.jsonl and train.log; prints Markdown.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RUNS = [
    ("pilot_control", "K=1 control", 1337),
    ("pilot_looped_cond", "K=2 step-conditioned", 1337),
    ("pilot_looped_naive", "K=2 naive (ablation)", 1337),
    ("pilot_control_s1338", "K=1 control", 1338),
    ("pilot_looped_cond_s1338", "K=2 step-conditioned", 1338),
    ("pilot_looped_cond_k3", "K=3 step-conditioned", 1337),
]
# Final validation CE measured in round 1 (HANDOFF_REPORT, RTX 3090, seed 1337).
ROUND1 = {"pilot_control": 3.770203, "pilot_looped_cond": 3.756036}
PEAK = re.compile(r"peak ([0-9.]+) GiB")


def load(run_dir: Path) -> dict | None:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    val = {r["step"]: r["loss"] for r in rows if r.get("event") == "validation"}
    train = [r for r in rows if r.get("event") == "train"]
    start = next((r for r in rows if r.get("event") == "start"), None)
    done = any(r.get("event") == "complete" for r in rows)
    end_time = rows[-1]["time_unix"] if rows else None
    peak = None
    log = run_dir / "train.log"
    if log.exists():
        peaks = [float(m) for m in PEAK.findall(log.read_text(errors="replace"))]
        peak = max(peaks) if peaks else None
    # Skip the first logged window: it includes torch.compile time.
    steady = [r["tokens_per_second"] for r in train[1:]] or [r["tokens_per_second"] for r in train]
    return {
        "val": val,
        "final": val[max(val)] if val else None,
        "final_step": max(val) if val else None,
        "complete": done,
        "tok_s": sum(steady) / len(steady) if steady else None,
        "minutes": (end_time - start["time_unix"]) / 60 if start and end_time else None,
        "peak_gib": peak,
    }


def fmt(x, spec=".6f"):
    return "-" if x is None else format(x, spec)


def delta(a, b):
    if a is None or b is None:
        return None
    return a["final"] - b["final"] if a["final"] is not None and b["final"] is not None else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = p.parse_args()

    data = {name: load(args.runs_root / name) for name, _, _ in RUNS}
    steps = sorted({s for d in data.values() if d for s in d["val"]})

    print("## Round-2 pilot summary (163,840,000 tokens, frozen val_l2 CE in nats)\n")
    head = "| Run | Variant | Seed | " + " | ".join(f"CE@{s}" for s in steps)
    print(head + " | Final CE | Done | Avg tok/s | Wall min | Peak GiB |")
    print("|" + "---|" * (3 + len(steps) + 5))
    for name, label, seed in RUNS:
        d = data[name]
        if d is None:
            print(f"| {name} | {label} | {seed} | " + " | ".join("-" for _ in steps) + " | not run | | | | |")
            continue
        cells = " | ".join(fmt(d["val"].get(s), ".4f") for s in steps)
        print(f"| {name} | {label} | {seed} | {cells} | {fmt(d['final'])} | "
              f"{'yes' if d['complete'] else 'NO'} | {fmt(d['tok_s'], ',.0f')} | "
              f"{fmt(d['minutes'], '.1f')} | {fmt(d['peak_gib'], '.2f')} |")

    print("\n## Key comparisons (negative = lower CE = better)\n")
    lines = []
    for name, ref in ROUND1.items():
        d = data[name]
        if d and d["final"] is not None:
            lines.append(f"- Reproducibility of round 1, {name}: {d['final']:.6f} now vs {ref:.6f} before "
                         f"(diff {d['final'] - ref:+.6f}). Large diffs mean the data or software changed.")
    c0, l0, n0 = data["pilot_control"], data["pilot_looped_cond"], data["pilot_looped_naive"]
    c1, l1, k3 = data["pilot_control_s1338"], data["pilot_looped_cond_s1338"], data["pilot_looped_cond_k3"]
    d_seed0, d_seed1 = delta(l0, c0), delta(l1, c1)
    noise = delta(c1, c0)
    if d_seed0 is not None:
        lines.append(f"- Looping effect, seed 1337 (cond - control): {d_seed0:+.4f}")
    if d_seed1 is not None:
        lines.append(f"- Looping effect, seed 1338 (cond - control): {d_seed1:+.4f}")
    if d_seed0 is not None and d_seed1 is not None:
        lines.append(f"- Mean looping effect over 2 seeds: {(d_seed0 + d_seed1) / 2:+.4f}")
    if noise is not None:
        lines.append(f"- Seed noise of the control (1338 - 1337): {noise:+.4f}  "
                     f"-> an effect is only convincing if clearly larger than |{abs(noise):.4f}|")
    if delta(n0, c0) is not None:
        lines.append(f"- Naive loop vs control (naive - control): {delta(n0, c0):+.4f}")
    if delta(l0, n0) is not None:
        lines.append(f"- Value of step conditioning (cond - naive): {delta(l0, n0):+.4f}  "
                     f"(the ablation: is the gain from the extra depth itself or from the per-pass modules?)")
    if delta(k3, l0) is not None:
        lines.append(f"- Dose-response K=3 vs K=2 (k3 - cond): {delta(k3, l0):+.4f}")
    print("\n".join(lines) if lines else "No completed runs found.")
    print("\nOne pilot seed pair is preliminary evidence, not a final result (docs/PROTOCOL.md).")


if __name__ == "__main__":
    main()
