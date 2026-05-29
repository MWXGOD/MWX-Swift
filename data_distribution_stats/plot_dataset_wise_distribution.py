#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/root/autodl-tmp/MWX-Swift/data_distribution_stats")
SUMMARY_CSV = OUT_DIR / "split_summary.csv"
DIST_CSV = OUT_DIR / "count_distributions.csv"
DATASETS = ["CoNLL04", "CSRTE", "ESRTE", "ReTACRED"]
SPLITS = ["train", "dev", "test"]
SPLIT_COLORS = {"train": "#4C78A8", "dev": "#F58518", "test": "#54A24B"}


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def annotate_percent(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def annotate_float(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def collect_dist(dist_rows):
    result = defaultdict(dict)
    for row in dist_rows:
        key = (row["dataset"], row["split"], row["distribution"])
        result[key][int(row["count"])] = int(row["samples"])
    return result


def plot_distribution_axis(ax, dist_map, dataset, dist_name, title, max_x=None):
    if max_x is None:
        max_x = 0
        for split in SPLITS:
            vals = dist_map[(dataset, split, dist_name)]
            if vals:
                max_x = max(max_x, max(vals))
    xs = np.arange(max_x + 1)
    width = 0.24
    for i, split in enumerate(SPLITS):
        mapping = dist_map[(dataset, split, dist_name)]
        total = sum(mapping.values())
        ys = [(mapping.get(int(x), 0) / total * 100) if total else 0 for x in xs]
        ax.bar(
            xs + (i - 1) * width,
            ys,
            width=width,
            label=split,
            color=SPLIT_COLORS[split],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Count per sample")
    ax.set_ylabel("Samples (%)")
    ax.set_xticks(xs)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_one_dataset(dataset, summary, dist_map):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), dpi=240)
    axes = axes.flatten()

    none_vals = [float(summary[(dataset, split)]["none_ratio"]) * 100 for split in SPLITS]
    x = np.arange(len(SPLITS))
    bars = axes[0].bar(
        x,
        none_vals,
        color=[SPLIT_COLORS[s] for s in SPLITS],
        edgecolor="white",
        linewidth=0.8,
    )
    axes[0].set_title("None Sample Ratio", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SPLITS)
    axes[0].set_ylabel("Ratio (%)")
    axes[0].set_ylim(0, max(70, max(none_vals) * 1.25 if none_vals else 1))
    axes[0].grid(axis="y", linestyle="--", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    annotate_percent(axes[0], bars)

    metric_names = ["Entities", "Positive Relations", "Positive Triples"]
    metric_keys = ["avg_entities_per_sample", "positive_relation_mentions", "avg_positive_triples_per_sample"]
    avg_values = {
        "Entities": [float(summary[(dataset, split)]["avg_entities_per_sample"]) for split in SPLITS],
        "Positive Relations": [
            int(summary[(dataset, split)]["positive_relation_mentions"]) / int(summary[(dataset, split)]["samples"])
            for split in SPLITS
        ],
        "Positive Triples": [float(summary[(dataset, split)]["avg_positive_triples_per_sample"]) for split in SPLITS],
    }
    width = 0.24
    mx = np.arange(len(metric_names))
    for i, split in enumerate(SPLITS):
        vals = [avg_values[name][i] for name in metric_names]
        bars = axes[1].bar(
            mx + (i - 1) * width,
            vals,
            width=width,
            label=split,
            color=SPLIT_COLORS[split],
            edgecolor="white",
            linewidth=0.6,
        )
        annotate_float(axes[1], bars)
    axes[1].set_title("Average Counts per Sample", fontsize=12, fontweight="bold")
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels(metric_names)
    axes[1].set_ylabel("Average count")
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False, ncol=3, loc="upper right")

    plot_distribution_axis(
        axes[2],
        dist_map,
        dataset,
        "entity_count_per_sample",
        "Entity Count Distribution",
    )
    plot_distribution_axis(
        axes[3],
        dist_map,
        dataset,
        "positive_triple_count_per_sample",
        "Positive Triple Count Distribution",
    )

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"{dataset} Data Distribution", fontsize=18, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / f"{dataset}_dataset_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_dataset_comparison(summary):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=240)
    x = np.arange(len(DATASETS))
    width = 0.24

    for i, split in enumerate(SPLITS):
        none_vals = [float(summary[(dataset, split)]["none_ratio"]) * 100 for dataset in DATASETS]
        axes[0].bar(x + (i - 1) * width, none_vals, width=width, label=split, color=SPLIT_COLORS[split])
        triple_vals = [float(summary[(dataset, split)]["avg_positive_triples_per_sample"]) for dataset in DATASETS]
        axes[1].bar(x + (i - 1) * width, triple_vals, width=width, label=split, color=SPLIT_COLORS[split])

    for ax, title, ylabel in [
        (axes[0], "None Sample Ratio", "Ratio (%)"),
        (axes[1], "Average Positive Triples per Sample", "Average count"),
    ]:
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=3)
    fig.suptitle("Dataset-Level Distribution Comparison", fontsize=17, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dataset_wise_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    summary_rows = read_csv(SUMMARY_CSV)
    dist_rows = read_csv(DIST_CSV)
    summary = {(r["dataset"], r["split"]): r for r in summary_rows}
    dist_map = collect_dist(dist_rows)

    for dataset in DATASETS:
        plot_one_dataset(dataset, summary, dist_map)
    plot_dataset_comparison(summary)

    print("Wrote dataset-wise PNG files:")
    for name in [f"{dataset}_dataset_distribution.png" for dataset in DATASETS] + ["dataset_wise_comparison.png"]:
        path = OUT_DIR / name
        print(f"{path} {path.stat().st_size}")


if __name__ == "__main__":
    main()

