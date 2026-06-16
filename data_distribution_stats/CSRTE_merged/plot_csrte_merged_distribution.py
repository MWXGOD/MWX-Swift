#!/usr/bin/env python3
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

DATA_ROOT = Path("/home/muwenxuan/data/SRTE_data/CSRTE")
OUT_DIR = Path("/root/autodl-tmp/MWX-Swift/data_distribution_stats/CSRTE_merged")
SPLITS = ["train", "dev", "test"]
NO_RELATIONS = {"none", "no_relation", "no relation", "no-relation", "na", "n/a"}

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D2D6DE",
    "axes.linewidth": 0.8,
    "savefig.facecolor": "white",
})

COLORS = {
    "entity": "#2B6CB0",
    "relation": "#C05621",
    "triple": "#5B3A8E",
    "negative": "#B6423C",
    "positive": "#1F7A6D",
    "grid": "#CBD5E1",
    "text": "#111827",
}


def is_no_relation(rel):
    return str(rel).strip().lower().replace(" ", "_") in {x.replace(" ", "_") for x in NO_RELATIONS}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def split_triple(triple):
    if isinstance(triple, str):
        parts = triple.split("##")
        if len(parts) >= 3:
            return parts[0].strip(), parts[1].strip(), "##".join(parts[2:]).strip()
    if isinstance(triple, (list, tuple)) and len(triple) >= 3:
        return str(triple[0]).strip(), str(triple[1]).strip(), str(triple[2]).strip()
    if isinstance(triple, dict):
        h = triple.get("head") or triple.get("subject") or triple.get("subj") or triple.get("h")
        r = triple.get("relation") or triple.get("rel") or triple.get("predicate") or triple.get("r")
        t = triple.get("tail") or triple.get("object") or triple.get("obj") or triple.get("t")
        if h is not None and r is not None and t is not None:
            return str(h).strip(), str(r).strip(), str(t).strip()
    return None


def style_axis(ax):
    ax.grid(axis="y", linestyle="-", linewidth=0.75, alpha=0.36, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D9DEE7")
    ax.spines["bottom"].set_color("#D9DEE7")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_fontfamily("Times New Roman")


def annotate_bars(ax, bars, min_label=0):
    ymax = max((bar.get_height() for bar in bars), default=0)
    for bar in bars:
        height = int(bar.get_height())
        if height <= min_label:
            continue
        ax.annotate(
            f"{height:,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            fontfamily="Times New Roman",
            color=COLORS["text"],
        )
    ax.set_ylim(0, ymax * 1.16 if ymax else 1)


def sorted_counter_items(counter):
    return sorted(counter.items(), key=lambda item: item[0])


def draw_bar(counter, title, xlabel, ylabel, out_name, color="#4C78A8"):
    items = sorted_counter_items(counter)
    labels = [str(x) for x, _ in items]
    ys = [y for _, y in items]
    xs = list(range(len(items)))
    fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=300)
    bars = ax.bar(xs, ys, color=color, edgecolor="white", linewidth=1.1, width=0.82)
    ax.set_title(title, fontweight="bold", pad=12, color=COLORS["text"], fontfamily="Times New Roman")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    style_axis(ax)
    annotate_bars(ax, bars, min_label=max(0, max(ys) * 0.025 if ys else 0))
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name, bbox_inches="tight")
    plt.close(fig)


def draw_pos_neg(pos, neg):
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    labels = ["Negative", "Positive"]
    values = [neg, pos]
    colors = [COLORS["negative"], COLORS["positive"]]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=1.0, width=0.52)
    ax.set_title("CSRTE Positive vs. Negative Samples", fontweight="bold", pad=12, color=COLORS["text"], fontfamily="Times New Roman")
    ax.set_ylabel("Number of samples")
    style_axis(ax)
    ax.set_ylim(0, max(values) * 1.18)
    total = pos + neg
    for bar, value in zip(bars, values):
        ratio = value / total * 100 if total else 0
        ax.annotate(
            f"{value:,}\n({ratio:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            fontfamily="Times New Roman",
            color=COLORS["text"],
        )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "csrte_positive_negative_samples.png", bbox_inches="tight")
    plt.close(fig)


def draw_panel(ax, counter, title, xlabel, color):
    items = sorted_counter_items(counter)
    labels = [str(x) for x, _ in items]
    ys = [y for _, y in items]
    xs = list(range(len(items)))
    bars = ax.bar(xs, ys, color=color, edgecolor="white", linewidth=0.9, width=0.84)
    ax.set_title(title, fontweight="bold", pad=8, color=COLORS["text"], fontfamily="Times New Roman")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Samples")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    style_axis(ax)
    annotate_bars(ax, bars, min_label=max(0, max(ys) * 0.08 if ys else 0))


def draw_combined(entity_dist, relation_dist, triple_dist, pos, neg):
    fig, axes = plt.subplots(1, 4, figsize=(23, 5.2), dpi=320)
    draw_panel(
        axes[0],
        entity_dist,
        "Entities",
        "Entities per sample",
        COLORS["entity"],
    )
    draw_panel(
        axes[1],
        relation_dist,
        "Relations",
        "Positive relation types per sample",
        COLORS["relation"],
    )
    draw_panel(
        axes[2],
        triple_dist,
        "Triples",
        "Positive triples per sample",
        COLORS["triple"],
    )

    labels = ["Negative", "Positive"]
    values = [neg, pos]
    bars = axes[3].bar(labels, values, color=[COLORS["negative"], COLORS["positive"]], edgecolor="white", linewidth=1.0, width=0.56)
    axes[3].set_title("Sample Type", fontweight="bold", pad=8, color=COLORS["text"], fontfamily="Times New Roman")
    axes[3].set_ylabel("Samples")
    style_axis(axes[3])
    axes[3].set_ylim(0, max(values) * 1.18)
    total = pos + neg
    for bar, value in zip(bars, values):
        ratio = value / total * 100 if total else 0
        axes[3].annotate(
            f"{value:,}\n{ratio:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            fontfamily="Times New Roman",
            color=COLORS["text"],
        )

    fig.suptitle("CSRTE Data Distribution", fontsize=22, fontweight="bold", fontfamily="Times New Roman", color=COLORS["text"], y=1.04)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "csrte_merged_distribution_overview.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "csrte_merged_distribution_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entity_dist = Counter()
    relation_dist = Counter()
    triple_dist = Counter()
    positive_samples = 0
    negative_samples = 0
    total_samples = 0

    for split in SPLITS:
        rows = load_json(DATA_ROOT / f"{split}.json")
        total_samples += len(rows)
        for row in rows:
            entities = [str(x).strip() for x in row.get("entities_list", []) if str(x).strip()]
            positive_relations = set()
            positive_triples = []
            for item in row.get("triplets_list", []) or []:
                triple = split_triple(item)
                if triple is None:
                    continue
                h, r, t = triple
                if not is_no_relation(r):
                    positive_triples.append((h, r, t))
                    positive_relations.add(r)

            entity_dist[len(entities)] += 1
            relation_dist[len(positive_relations)] += 1
            triple_dist[len(positive_triples)] += 1
            if positive_triples:
                positive_samples += 1
            else:
                negative_samples += 1

    draw_bar(
        entity_dist,
        "CSRTE Entity Count Distribution",
        "Number of entities in a sample",
        "Number of samples",
        "csrte_entity_count_distribution.png",
        COLORS["entity"],
    )
    draw_bar(
        relation_dist,
        "CSRTE Relation Count Distribution",
        "Number of positive relation types in a sample",
        "Number of samples",
        "csrte_relation_count_distribution.png",
        COLORS["relation"],
    )
    draw_bar(
        triple_dist,
        "CSRTE Triple Count Distribution",
        "Number of positive triples in a sample",
        "Number of samples",
        "csrte_triple_count_distribution.png",
        COLORS["triple"],
    )
    draw_pos_neg(positive_samples, negative_samples)
    draw_combined(entity_dist, relation_dist, triple_dist, positive_samples, negative_samples)

    summary = {
        "dataset": "CSRTE",
        "splits": SPLITS,
        "total_samples": total_samples,
        "positive_samples": positive_samples,
        "negative_samples": negative_samples,
        "entity_count_distribution": dict(sorted(entity_dist.items())),
        "relation_count_distribution": dict(sorted(relation_dist.items())),
        "triple_count_distribution": dict(sorted(triple_dist.items())),
    }
    with (OUT_DIR / "csrte_merged_distribution_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Wrote images to", OUT_DIR)


if __name__ == "__main__":
    main()

