"""Summarize the bigram pilot: paired (same seed, same machine) effect of the bigram table.

Standard library only. Reads runs/<name>/metrics.jsonl and train.log; prints Markdown.
Negative deltas = lower validation CE = better.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RUNS = [
    ("pilot_loop_naive", "K=2 naive", "none", 1337),
    ("pilot_loop_naive_bigram", "K=2 naive", "bigram", 1337),
    ("pilot_loop_naive_s1338", "K=2 naive", "none", 1338),
    ("pilot_loop_naive_bigram_s1338", "K=2 naive", "bigram", 1338),
    ("pilot_loop_naive_unigram", "K=2 naive", "unigram", 1337),
    ("pilot_control", "K=1", "none", 1337),
    ("pilot_control_bigram", "K=1", "bigram", 1337),
]
# Pairs: (with table, without table, label).
PAIRS = [
    ("pilot_loop_naive_bigram", "pilot_loop_naive", "Bigram effect on the loop, seed 1337"),
    ("pilot_loop_naive_bigram_s1338", "pilot_loop_naive_s1338", "Bigram effect on the loop, seed 1338"),
    ("pilot_loop_naive_unigram", "pilot_loop_naive", "Unigram table (ablation) on the loop, seed 1337"),
    ("pilot_control_bigram", "pilot_control", "Bigram effect without the loop (K=1), seed 1337"),
]
# Round-2 values (other machine, 30/11/2026) for a cross-machine sanity check only.
ROUND2 = {"pilot_loop_naive": 3.757023, "pilot_control": 3.770014}
PEAK = re.compile(r"peak ([0-9.]+) GiB")
PARAMS = re.compile(r"trainable parameters: ([0-9,]+)")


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
    peak = params = None
    log = run_dir / "train.log"
    if log.exists():
        text = log.read_text(errors="replace")
        peaks = [float(m) for m in PEAK.findall(text)]
        peak = max(peaks) if peaks else None
        found = PARAMS.findall(text)
        params = int(found[-1].replace(",", "")) if found else None
    run_args = (start or {}).get("args", {})
    # Skip the first logged window: it includes torch.compile time.
    steady = [r["tokens_per_second"] for r in train[1:]] or [r["tokens_per_second"] for r in train]
    return {
        "val": val,
        "final": val[max(val)] if val else None,
        "complete": done,
        "tok_s": sum(steady) / len(steady) if steady else None,
        "minutes": (end_time - start["time_unix"]) / 60 if start and end_time else None,
        "peak_gib": peak,
        "params": params,
        "seed": run_args.get("seed"),
        "table": (f"{run_args.get('bigram_mode')} {run_args.get('bigram_buckets'):,}x{run_args.get('bigram_dim')}"
                  if run_args.get("bigram_buckets") else "none"),
    }


def fmt(x, spec=".6f"):
    return "-" if x is None else format(x, spec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = p.parse_args()

    data = {name: load(args.runs_root / name) for name, *_ in RUNS}
    steps = sorted({s for d in data.values() if d for s in d["val"]})

    print("## Bigram pilot summary (163,840,000 tokens, frozen val_l2 CE in nats)\n")
    head = "| Run | Model | Table (from metrics) | Seed | Params | " + " | ".join(f"CE@{s}" for s in steps)
    print(head + " | Final CE | Done | Avg tok/s | Wall min | Peak GiB |")
    print("|" + "---|" * (5 + len(steps) + 5))
    for name, model, table, seed in RUNS:
        d = data[name]
        if d is None:
            continue
        cells = " | ".join(fmt(d["val"].get(s), ".4f") for s in steps)
        print(f"| {name} | {model} | {d['table']} | {d['seed']} | {fmt(d['params'], ',d')} | {cells} | "
              f"{fmt(d['final'])} | {'yes' if d['complete'] else 'NO'} | {fmt(d['tok_s'], ',.0f')} | "
              f"{fmt(d['minutes'], '.1f')} | {fmt(d['peak_gib'], '.2f')} |")
    missing = [name for name, *_ in RUNS if data[name] is None]
    if missing:
        print(f"\nNot run: {', '.join(missing)}")

    print("\n## Paired comparisons (with table - without table; negative = better)\n")
    lines = []
    bigram_effects = []
    for with_t, without_t, label in PAIRS:
        a, b = data[with_t], data[without_t]
        if not (a and b and a["final"] is not None and b["final"] is not None):
            continue
        per_step = ", ".join(
            f"@{s}: {a['val'][s] - b['val'][s]:+.4f}" for s in steps if s in a["val"] and s in b["val"]
        )
        effect = a["final"] - b["final"]
        lines.append(f"- {label}: **{effect:+.4f}** (per step {per_step})")
        if with_t.startswith("pilot_loop_naive_bigram"):
            bigram_effects.append(effect)
        if a["tok_s"] and b["tok_s"]:
            lines.append(f"  - speed: {a['tok_s'] / b['tok_s']:.3f}x tokens/s of the run without the table")
    if len(bigram_effects) == 2:
        lines.append(f"- Mean bigram effect on the loop over 2 seeds: **{sum(bigram_effects) / 2:+.4f}**")
    n0, n1 = data["pilot_loop_naive"], data["pilot_loop_naive_s1338"]
    if n0 and n1 and n0["final"] is not None and n1["final"] is not None:
        noise = n1["final"] - n0["final"]
        lines.append(f"- Seed noise of the loop without bigram (1338 - 1337): {noise:+.4f} "
                     f"-> a bigram effect is convincing only if clearly larger than |{abs(noise):.4f}| "
                     f"and both seeds point the same way")
    bg, uni = data["pilot_loop_naive_bigram"], data["pilot_loop_naive_unigram"]
    if bg and uni and bg["final"] is not None and uni["final"] is not None:
        lines.append(f"- Bigram vs unigram table (same size, seed 1337): {bg['final'] - uni['final']:+.4f} "
                     f"(negative = the previous-token context matters, not just the extra parameters)")
    for name, ref in ROUND2.items():
        d = data[name]
        if d and d["final"] is not None:
            lines.append(f"- Cross-machine check, {name}: {d['final']:.6f} here vs {ref:.6f} in round 2 "
                         f"(diff {d['final'] - ref:+.6f}; only same-machine pairs are used above)")
    print("\n".join(lines) if lines else "No completed pairs found.")
    print("\nA 164M-token pilot with two seeds is preliminary evidence, not a final result (docs/PROTOCOL.md).")


if __name__ == "__main__":
    main()
