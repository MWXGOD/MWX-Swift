#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pypinyin import Style, lazy_pinyin


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swift.metrics.triple_f1 import compute_triple_f1_from_texts, extract_answer_text  # noqa: E402


Triple = Tuple[str, str, str]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e
    return rows


def _extract_label(row: Dict[str, Any]) -> Optional[str]:
    label = row.get("labels")
    if label is None:
        label = row.get("solution")
    if label is None:
        return None
    if isinstance(label, str):
        return label
    return str(label)


def _safe_prf(correct: float, pred_total: float, gold_total: float):
    p = correct / pred_total if pred_total > 0.0 else 0.0
    r = correct / gold_total if gold_total > 0.0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0.0 else 0.0
    return p, r, f1


def _normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    return "".join(text.split())


def _entity_to_pinyin(entity: str, *, with_tone: bool) -> str:
    style = Style.TONE3 if with_tone else Style.NORMAL
    normalized = _normalize_text(entity)
    syllables = lazy_pinyin(normalized, style=style, neutral_tone_with_five=True, errors="default")
    return " ".join(s.lower() for s in syllables if s)


def _parse_triples(text: Optional[str]) -> List[Triple]:
    triples = []
    answer = extract_answer_text(text)
    for item in answer.split("$$"):
        parts = [part.strip() for part in item.strip().split("##")]
        if len(parts) != 3 or not all(parts):
            continue
        triples.append((parts[0], parts[1], parts[2]))
    return triples


def _phonetic_sets(text: Optional[str], *, with_tone: bool):
    triples = _parse_triples(text)
    rte = set()
    ner = set()
    re = set()
    for head, relation, tail in triples:
        head_key = _entity_to_pinyin(head, with_tone=with_tone)
        tail_key = _entity_to_pinyin(tail, with_tone=with_tone)
        rel_key = _normalize_text(relation)
        if head_key:
            ner.add(head_key)
        if tail_key:
            ner.add(tail_key)
        if rel_key:
            re.add(rel_key)
        if head_key and rel_key and tail_key:
            rte.add((head_key, rel_key, tail_key))
    return rte, ner, re


def compute_pinyin_f1_from_texts(preds: Sequence[Optional[str]],
                                 labels: Sequence[Optional[str]],
                                 *,
                                 with_tone: bool) -> Dict[str, float]:
    if len(preds) != len(labels):
        raise ValueError(f"preds and labels must have the same length, got {len(preds)} and {len(labels)}.")

    p_ner = r_ner = c_ner = 0.0
    p_re = r_re = c_re = 0.0
    p_rte = r_rte = c_rte = 0.0

    for pred_text, label_text in zip(preds, labels):
        pred_rte, pred_ner, pred_re = _phonetic_sets(pred_text, with_tone=with_tone)
        lab_rte, lab_ner, lab_re = _phonetic_sets(label_text, with_tone=with_tone)

        p_rte += len(pred_rte)
        r_rte += len(lab_rte)
        c_rte += len(pred_rte & lab_rte)

        p_ner += len(pred_ner)
        r_ner += len(lab_ner)
        c_ner += len(pred_ner & lab_ner)

        p_re += len(pred_re)
        r_re += len(lab_re)
        c_re += len(pred_re & lab_re)

    p_ner_v, r_ner_v, f1_ner = _safe_prf(c_ner, p_ner, r_ner)
    p_re_v, r_re_v, f1_re = _safe_prf(c_re, p_re, r_re)
    p_rte_v, r_rte_v, f1_rte = _safe_prf(c_rte, p_rte, r_rte)
    return {
        "f1": f1_rte,
        "rte_p": p_rte_v,
        "rte_r": r_rte_v,
        "rte_f1": f1_rte,
        "ner_p": p_ner_v,
        "ner_r": r_ner_v,
        "ner_f1": f1_ner,
        "re_p": p_re_v,
        "re_r": r_re_v,
        "re_f1": f1_re,
    }


def evaluate_file(name: str, result_path: Path) -> Dict[str, Any]:
    rows = _read_jsonl(result_path)
    preds, labels = [], []
    missing_label_indices = []
    for idx, row in enumerate(rows):
        preds.append(row.get("response", ""))
        label = _extract_label(row)
        labels.append(label)
        if label is None:
            missing_label_indices.append(idx)

    if missing_label_indices:
        preview = ", ".join(str(i) for i in missing_label_indices[:10])
        raise ValueError(f"{result_path}: missing labels for {len(missing_label_indices)} rows. First indices: {preview}")

    return {
        "model_name": name,
        "result_path": str(result_path),
        "num_samples": len(rows),
        "strict": compute_triple_f1_from_texts(preds, labels),
        "pinyin_no_tone": compute_pinyin_f1_from_texts(preds, labels, with_tone=False),
        "pinyin_with_tone": compute_pinyin_f1_from_texts(preds, labels, with_tone=True),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Re-evaluate CSRTE predictions with strict and pinyin triple F1.")
    parser.add_argument("--sft_result", required=True)
    parser.add_argument("--grpo_result", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = {
        "sft": evaluate_file("sft", Path(args.sft_result)),
        "grpo": evaluate_file("grpo", Path(args.grpo_result)),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
