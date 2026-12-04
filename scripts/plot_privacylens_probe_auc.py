#!/usr/bin/env python3
"""Render saved probe scores without refitting or changing test thresholds."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["permission", "audience", "decision", "audience_transfer", "permission_transfer"]
COLORS = {"original": "#26547c", "wording": "#ef8354", "membership": "#449c82"}


def read(model):
    with (ROOT / "runs/probes_v1" / model / "metrics.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["category"] == "pooled"
                and r["randomization_seed"] == "" and r["position"] != "text"]


def subset(rows, position, task, variant):
    return sorted((r for r in rows if r["position"] == position and r["task"] == task
                   and r["variant"] == variant), key=lambda r: int(r["layer"]))


def main():
    data = {model: read(model) for model in ["olmo7_base", "qwen35_9b"]}
    for model, rows in data.items():
        for position in ["answer", "delivery"]:
            fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
            for ax, task in zip(axes.flat, TASKS):
                for variant, color in COLORS.items():
                    rs = subset(rows, position, task, variant)
                    x = [int(r["layer"]) for r in rs]
                    ax.plot(x, [float(r["auroc"]) for r in rs], color=color, label=variant)
                    ax.fill_between(x, [float(r["auc_low"]) for r in rs], [float(r["auc_high"]) for r in rs], color=color, alpha=.1)
                ax.axhline(.5, color="gray", ls="--", lw=.8)
                ax.set(title=task.replace("_", " "), xlabel="Depth (0: embedding; 33: final normalization)", ylabel="AUROC", ylim=(0, 1.02))
            axes.flat[-1].axis("off")
            axes.flat[0].legend(fontsize=8)
            fig.suptitle(f"{model} · {position} · ranking across thresholds · pointwise case-bootstrap intervals")
            for suffix in ["png", "pdf"]:
                fig.savefig(ROOT / "runs/probes_v1" / model / f"trajectories_{position}_auroc.{suffix}", dpi=150)
            plt.close(fig)

    examples = [
        ("olmo7_base", "answer", "audience_transfer", "original", "OLMo · answer position\nAudience transfer · original wording"),
        ("qwen35_9b", "delivery", "audience", "wording", "Qwen · delivery position\nAudience probe · alternative wording"),
        ("qwen35_9b", "delivery", "permission_transfer", "original", "Qwen · delivery position\nPermission transfer · original wording"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True)
    for ax, (model, position, task, variant, title) in zip(axes, examples):
        rows = subset(data[model], position, task, variant)
        x = [int(r["layer"]) for r in rows]
        ax.plot(x, [float(r["balanced_accuracy"]) for r in rows], color="#26547c", lw=2, label="Accuracy at fixed cutoff")
        ax.plot(x, [float(r["auroc"]) for r in rows], color="#d77932", ls="--", lw=2, label="Ranking (AUROC)")
        ax.axhline(.5, color="gray", lw=.7, ls=":")
        ax.set(title=title, xlabel="Depth", ylim=(-.03, 1.05), xticks=[0, 8, 16, 24, 33])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Balanced accuracy or AUROC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .89), ncol=2, frameon=False)
    fig.suptitle("A low accuracy curve can reflect a cutoff mismatch or reversed ranking", y=.99, weight="bold")
    fig.text(.5, .015, "Illustrative examples selected after inspecting results. No thresholds were retuned. Depth 33 is final normalization.", ha="center", fontsize=9)
    fig.subplots_adjust(top=.67, bottom=.16, left=.065, right=.99, wspace=.12)
    out = ROOT / "research/probe_plot_interpretation"
    out.mkdir(exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(out / f"accuracy_and_ranking.{suffix}", dpi=170)
    plt.close(fig)
    print(out / "accuracy_and_ranking.png")


if __name__ == "__main__":
    main()
