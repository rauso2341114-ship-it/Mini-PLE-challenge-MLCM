"""Compare validation cross-entropy, throughput, and elapsed time across runs."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_run_summary(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics log: {metrics_path}")
    records = [
        json.loads(line)
        for line in metrics_path.read_text().splitlines()
        if line.strip()
    ]
    train_rows = [r for r in records if r.get("event") == "train"]
    val_rows = [r for r in records if r.get("event") == "validation"]
    start_row = next((r for r in records if r.get("event") == "start"), {})
    end_row = records[-1] if records else {}
    if not val_rows:
        raise ValueError(f"No validation records found in {metrics_path}")

    final_val = val_rows[-1]
    best_val = min(val_rows, key=lambda r: r["loss"])
    avg_tok_s = (
        sum(r["tokens_per_second"] for r in train_rows) / len(train_rows)
        if train_rows
        else 0.0
    )
    elapsed_s = (
        float(end_row.get("time_unix", 0.0)) - float(start_row.get("time_unix", 0.0))
        if start_row and end_row
        else 0.0
    )
    cfg = start_row.get("model_config", {})
    return {
        "name": run_dir.name,
        "dir": run_dir,
        "loop_repeats": cfg.get("loop_repeats", 1),
        "step_conditioning": cfg.get("loop_step_conditioning", True),
        "val_rows": val_rows,
        "final_tokens": int(final_val["tokens"]),
        "final_loss": float(final_val["loss"]),
        "final_ppl": math.exp(min(float(final_val["loss"]), 20.0)),
        "best_loss": float(best_val["loss"]),
        "avg_tok_s": avg_tok_s,
        "elapsed_s": max(0.0, elapsed_s),
    }


def save_overlay_plot(summaries: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for s in summaries:
        xs = [r["tokens"] / 1e6 for r in s["val_rows"]]
        ys = [r["loss"] for r in s["val_rows"]]
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.6, label=s["name"])
    ax.set_title("Frozen L2 Validation Cross-Entropy Comparison")
    ax.set_xlabel("Consumed training tokens (millions)")
    ax.set_ylabel("Full-vocabulary validation CE (nats) ↓")
    ax.grid(alpha=0.3)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        target = out_path.with_suffix(f".{ext}")
        tmp = out_path.with_suffix(f".{ext}.tmp")
        fig.savefig(tmp, format=ext, dpi=150)
        os.replace(tmp, target)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="Run directories to compare (first is control)")
    parser.add_argument("--plot-out", type=Path, default=Path("runs/comparison.png"))
    args = parser.parse_args()

    summaries = [load_run_summary(d) for d in args.run_dirs]
    control_loss = summaries[0]["final_loss"]

    header = (
        "| Run | Loop K | Step Cond | Tokens | Final Val CE ↓ | Δ vs Control | Perplexity ↓ | Avg tok/s | Elapsed (min) |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|"
    )
    print(header)
    for idx, s in enumerate(summaries):
        delta = s["final_loss"] - control_loss
        delta_str = "baseline" if idx == 0 else f"{delta:+.4f}"
        cond_str = "—" if s["loop_repeats"] == 1 else ("yes" if s["step_conditioning"] else "no")
        print(
            f"| {s['name']} | {s['loop_repeats']} | {cond_str} | {s['final_tokens']:,} | "
            f"{s['final_loss']:.6f} | {delta_str} | {s['final_ppl']:.3f} | "
            f"{s['avg_tok_s']:,.0f} | {s['elapsed_s'] / 60.0:.1f} |"
        )

    save_overlay_plot(summaries, args.plot_out)
    print(f"\nSaved overlay plot to {args.plot_out}")


if __name__ == "__main__":
    main()
