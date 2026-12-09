"""
Plot multi-arm assembly benchmark metrics from CSV into a 4-panel figure.
Usage:
    python plot_benchmark.py --csv benchmark_m3.csv --out benchmark_m3.png
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_rows(csv_path: str) -> list[dict]:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["completed"] = r["completed"].strip().lower() == "true"
        r["waves"] = int(r["waves"])
        r["arm_actions"] = int(r["arm_actions"])
        r["faults_injected"] = int(r["faults_injected"])
        r["mean_xy_err_mm"] = float(r["mean_xy_err_mm"])
        r["wall_time_s"] = float(r["wall_time_s"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="benchmark_m3.csv")
    parser.add_argument("--out", default="benchmark_m3.png")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        raise SystemExit(f"No rows found in {args.csv}")

    blueprints = list(dict.fromkeys(r["blueprint"] for r in rows))
    profiles = list(dict.fromkeys(r["profile"] for r in rows))

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["blueprint"], r["profile"])].append(r)

    x = list(range(len(blueprints)))
    width = 0.72 / max(1, len(profiles))
    colors = ["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    fig.suptitle(f"Multi-Arm Assembly Benchmark — {Path(args.csv).name} ({len(rows)} episodes)", fontsize=13, fontweight="bold")

    def plot_bars(ax, metric_fn, title, ylabel, fmt="{:.1f}", ylim=None, annotate_faults=False):
        for p_idx, prof in enumerate(profiles):
            offsets = [i + (p_idx - (len(profiles) - 1) / 2) * width for i in x]
            vals = []
            fault_avgs = []
            for bp in blueprints:
                grp = grouped.get((bp, prof), [])
                vals.append(metric_fn(grp) if grp else 0.0)
                fault_avgs.append(statistics.mean(r["faults_injected"] for r in grp) if grp else 0.0)

            label = "Clean" if prof == "clean" else prof.replace("noisy_", "Noisy ")
            bars = ax.bar(offsets, vals, width=width * 0.9, label=label, color=colors[p_idx % len(colors)], edgecolor="#0f172a", linewidth=0.6)
            for bar, v, f_avg in zip(bars, vals, fault_avgs):
                txt = fmt.format(v)
                if annotate_faults and f_avg > 0:
                    txt += f"\n({f_avg:.1f}f)"
                ax.text(bar.get_x() + bar.get_width() / 2, v, txt, ha="center", va="bottom", fontsize=8)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(blueprints, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8)

    # 1. Completion Rate
    plot_bars(
        axes[0, 0],
        lambda g: 100.0 * sum(1 for r in g if r["completed"]) / len(g),
        "Completion Rate (%)",
        "Success (%)",
        fmt="{:.0f}%",
        ylim=(0, 118),
    )

    # 2. Waves & Fault Recovery Overhead
    plot_bars(
        axes[0, 1],
        lambda g: statistics.mean(r["waves"] for r in g),
        "Mean Parallel Waves (with Avg Faults)",
        "Waves",
        fmt="{:.1f}",
        annotate_faults=True,
    )

    # 3. Wall-Clock Time
    plot_bars(
        axes[1, 0],
        lambda g: statistics.mean(r["wall_time_s"] for r in g),
        "Mean Wall-Clock Time",
        "Seconds (s)",
        fmt="{:.1f}s",
    )

    # 4. Mean XY Placement Accuracy
    plot_bars(
        axes[1, 1],
        lambda g: statistics.mean(r["mean_xy_err_mm"] for r in g),
        "Mean Placement XY Error",
        "Error (mm)",
        fmt="{:.2f}",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(args.out, dpi=150)
    print(f"[SAVED] {args.out}")
    plt.show()


if __name__ == "__main__":
    main()