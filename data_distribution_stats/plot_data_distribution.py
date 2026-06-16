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


def autolabel(ax, bars, integer=True):
    for bar in bars:
        height = bar.get_height()
        if height <= 0:
            continue
        text = f"{int(height):,}" if integer else f"{height:.2f}"
        ax.annotate(
            text,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90 if height > 9999 else 0,
        )


def plot_overview(summary):
    by_metric = {
        "None samples": "none_samples",
        "Entity mentions": "entity_mentions",
        "Relation mentions": "positive_relation_mentions",
        "Triples": "positive_triples",
    }
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=220)
    axes = axes.flatten()
    x = np.arange(len(DATASETS))
    width = 0.24

    for ax, (title, key) in zip(axes, by_metric.items()):
        for i, split in enumerate(SPLITS):
            vals = [int(summary[(dataset, split)][key]) for dataset in DATASETS]
            bars = ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                label=split,
                color=SPLIT_COLORS[split],
                edgecolor="white",
                linewidth=0.7,
            )
            autolabel(ax, bars)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS, fontsize=10)
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(y=0.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Dataset Statistics by Split", fontsize=18, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "dataset_split_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_none_ratio(summary):
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=220)
    x = np.arange(len(DATASETS))
    width = 0.24
    for i, split in enumerate(SPLITS):
        vals = [float(summary[(dataset, split)]["none_ratio"]) * 100 for dataset in DATASETS]
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width=width,
            label=split,
            color=SPLIT_COLORS[split],
            edgecolor="white",
            linewidth=0.7,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_title("None Sample Ratio by Dataset and Split", fontsize=15, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel("None sample ratio (%)")
    ax.set_ylim(0, max(70, ax.get_ylim()[1]))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "none_sample_ratio.png", bbox_inches="tight")
    plt.close(fig)


def plot_count_distributions(dist_rows):
    target_names = [
        ("entity_count_per_sample", "Entities per sample"),
        ("positive_relation_type_count_per_sample", "Positive relation types per sample"),
        ("positive_triple_count_per_sample", "Positive triples per sample"),
    ]
    rows_by_key = defaultdict(list)
    for row in dist_rows:
        rows_by_key[(row["dataset"], row["split"], row["distribution"])].append(row)

    for dist_name, title in target_names:
        fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=220)
        axes = axes.flatten()
        for ax, dataset in zip(axes, DATASETS):
            max_count = 0
            for split in SPLITS:
                values = rows_by_key[(dataset, split, dist_name)]
                if values:
                    max_count = max(max_count, max(int(v["count"]) for v in values))
            xs = np.arange(max_count + 1)
            width = 0.24
            for i, split in enumerate(SPLITS):
                mapping = {int(v["count"]): int(v["samples"]) for v in rows_by_key[(dataset, split, dist_name)]}
                ys = [mapping.get(int(x), 0) for x in xs]
                ax.bar(
                    xs + (i - 1) * width,
                    ys,
                    width=width,
                    label=split,
                    color=SPLIT_COLORS[split],
                    edgecolor="white",
                    linewidth=0.5,
                )
            ax.set_title(dataset, fontsize=13, fontweight="bold")
            ax.set_xlabel(title)
            ax.set_ylabel("Samples")
            ax.set_xticks(xs)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.985))
        fig.suptitle(title + " Distribution", fontsize=18, fontweight="bold", y=1.03)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_name = {
            "entity_count_per_sample": "entity_count_distribution.png",
            "positive_relation_type_count_per_sample": "relation_count_distribution.png",
            "positive_triple_count_per_sample": "triple_count_distribution.png",
        }[dist_name]
        fig.savefig(OUT_DIR / out_name, bbox_inches="tight")
        plt.close(fig)


def main():
    summary_rows = read_csv(SUMMARY_CSV)
    dist_rows = read_csv(DIST_CSV)
    summary = {(r["dataset"], r["split"]): r for r in summary_rows}
    plot_overview(summary)
    plot_none_ratio(summary)
    plot_count_distributions(dist_rows)
    print("Wrote PNG files:")
    for name in [
        "dataset_split_overview.png",
        "none_sample_ratio.png",
        "entity_count_distribution.png",
        "relation_count_distribution.png",
        "triple_count_distribution.png",
    ]:
        path = OUT_DIR / name
        print(f"{path} {path.stat().st_size}")


if __name__ == "__main__":
    main()

