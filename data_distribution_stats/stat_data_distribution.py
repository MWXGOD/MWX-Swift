#!/usr/bin/env python3
import csv
import json
from collections import Counter
from pathlib import Path

DATA_ROOT = Path("/root/autodl-fs/data/SRTE_data")
OUT_DIR = Path("/root/autodl-tmp/MWX-Swift/data_distribution_stats")
DATASETS = ["CoNLL04", "CSRTE", "ESRTE", "ReTACRED"]
SPLITS = ["train", "dev", "test"]
NO_RELATIONS = {"none", "no_relation", "no relation", "no-relation", "na", "n/a"}


def norm_rel(rel):
    return str(rel).strip()


def is_no_relation(rel):
    value = norm_rel(rel).lower().replace(" ", "_")
    return value in {x.replace(" ", "_") for x in NO_RELATIONS}


def load_rows(path):
    with path.open("r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "examples", "samples"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return list(obj.values())
    raise TypeError(f"Unsupported JSON format: {path}")


def split_triple(triple):
    if isinstance(triple, str):
        parts = triple.split("##")
        if len(parts) >= 3:
            return parts[0].strip(), parts[1].strip(), "##".join(parts[2:]).strip()
        return None
    if isinstance(triple, dict):
        h = triple.get("head") or triple.get("subject") or triple.get("subj") or triple.get("h")
        r = triple.get("relation") or triple.get("rel") or triple.get("predicate") or triple.get("r")
        t = triple.get("tail") or triple.get("object") or triple.get("obj") or triple.get("t")
        if h is not None and r is not None and t is not None:
            return str(h).strip(), str(r).strip(), str(t).strip()
    if isinstance(triple, (list, tuple)) and len(triple) >= 3:
        return str(triple[0]).strip(), str(triple[1]).strip(), str(triple[2]).strip()
    return None


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    count_dist_rows = []
    relation_type_rows = []
    all_stats = {}

    for ds in DATASETS:
        all_stats[ds] = {}
        for split in SPLITS:
            path = DATA_ROOT / ds / f"{split}.json"
            if not path.exists():
                path = DATA_ROOT / ds / f"{split}.jsonl"
            rows = load_rows(path)

            entity_count_dist = Counter()
            relation_count_dist = Counter()
            positive_relation_count_dist = Counter()
            triple_count_dist = Counter()
            positive_triple_count_dist = Counter()
            relation_type_dist = Counter()
            all_entities = Counter()
            all_relations = Counter()
            all_positive_relations = Counter()
            all_triples = Counter()
            all_positive_triples = Counter()
            none_samples = 0

            for row in rows:
                entities = [str(x).strip() for x in row.get("entities_list", []) if str(x).strip()]
                relations = [norm_rel(x) for x in row.get("relations_list", []) if norm_rel(x)]
                triples_raw = row.get("triplets_list", []) or []
                triples = []
                positive_triples = []
                positive_relations_in_sample = set()

                for item in triples_raw:
                    triple = split_triple(item)
                    if triple is None:
                        continue
                    h, r, t = triple
                    triples.append((h, r, t))
                    if not is_no_relation(r):
                        positive_triples.append((h, r, t))
                        positive_relations_in_sample.add(r)
                        relation_type_dist[r] += 1

                if not positive_triples:
                    none_samples += 1

                entity_count_dist[len(entities)] += 1
                relation_count_dist[len(set(relations))] += 1
                positive_relation_count_dist[len(positive_relations_in_sample)] += 1
                triple_count_dist[len(triples)] += 1
                positive_triple_count_dist[len(positive_triples)] += 1

                all_entities.update(entities)
                all_relations.update(relations)
                all_positive_relations.update(r for r in relations if not is_no_relation(r))
                all_triples.update(triples)
                all_positive_triples.update(positive_triples)

            n = len(rows)
            summary = {
                "dataset": ds,
                "split": split,
                "samples": n,
                "none_samples": none_samples,
                "none_ratio": round(none_samples / n, 6) if n else 0,
                "entity_mentions": sum(all_entities.values()),
                "unique_entities": len(all_entities),
                "relation_mentions": sum(all_relations.values()),
                "relation_types": len(all_relations),
                "positive_relation_mentions": sum(all_positive_relations.values()),
                "positive_relation_types": len(all_positive_relations),
                "triples": sum(all_triples.values()),
                "unique_triples": len(all_triples),
                "positive_triples": sum(all_positive_triples.values()),
                "unique_positive_triples": len(all_positive_triples),
                "avg_entities_per_sample": round(sum(all_entities.values()) / n, 4) if n else 0,
                "avg_positive_triples_per_sample": round(sum(all_positive_triples.values()) / n, 4) if n else 0,
            }
            summary_rows.append(summary)

            for name, counter in [
                ("entity_count_per_sample", entity_count_dist),
                ("relation_type_count_per_sample", relation_count_dist),
                ("positive_relation_type_count_per_sample", positive_relation_count_dist),
                ("triple_count_per_sample", triple_count_dist),
                ("positive_triple_count_per_sample", positive_triple_count_dist),
            ]:
                for count, sample_num in sorted(counter.items()):
                    count_dist_rows.append({
                        "dataset": ds,
                        "split": split,
                        "distribution": name,
                        "count": count,
                        "samples": sample_num,
                        "ratio": round(sample_num / n, 6) if n else 0,
                    })

            for rel, cnt in sorted(relation_type_dist.items(), key=lambda x: (-x[1], x[0])):
                relation_type_rows.append({
                    "dataset": ds,
                    "split": split,
                    "relation": rel,
                    "positive_triples": cnt,
                })

            all_stats[ds][split] = {
                "summary": summary,
                "distributions": {
                    "entity_count_per_sample": dict(sorted(entity_count_dist.items())),
                    "relation_type_count_per_sample": dict(sorted(relation_count_dist.items())),
                    "positive_relation_type_count_per_sample": dict(sorted(positive_relation_count_dist.items())),
                    "triple_count_per_sample": dict(sorted(triple_count_dist.items())),
                    "positive_triple_count_per_sample": dict(sorted(positive_triple_count_dist.items())),
                    "positive_relation_type_distribution": dict(sorted(relation_type_dist.items(), key=lambda x: (-x[1], x[0]))),
                },
                "source_path": str(path),
            }

    summary_fields = list(summary_rows[0].keys())
    write_csv(OUT_DIR / "split_summary.csv", summary_rows, summary_fields)
    write_csv(OUT_DIR / "count_distributions.csv", count_dist_rows, ["dataset", "split", "distribution", "count", "samples", "ratio"])
    write_csv(OUT_DIR / "relation_type_distribution.csv", relation_type_rows, ["dataset", "split", "relation", "positive_triples"])
    with (OUT_DIR / "data_distribution_stats.json").open("w", encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)

    md = [
        "# Data Distribution Statistics",
        "",
        "None samples are samples with zero positive relation triples. `no_relation` triples are excluded from positive relation/triple counts.",
        "",
        "## Split Summary",
        "",
        "| Dataset | Split | Samples | None | None % | Entity mentions | Unique entities | Relation types | Positive relation types | Positive triples | Unique positive triples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['dataset']} | {r['split']} | {r['samples']} | {r['none_samples']} | "
            f"{r['none_ratio'] * 100:.2f} | {r['entity_mentions']} | {r['unique_entities']} | "
            f"{r['relation_types']} | {r['positive_relation_types']} | {r['positive_triples']} | "
            f"{r['unique_positive_triples']} |"
        )
    md.append("")
    (OUT_DIR / "README.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote stats to {OUT_DIR}")
    print((OUT_DIR / "split_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

