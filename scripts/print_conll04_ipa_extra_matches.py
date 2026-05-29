#!/usr/bin/env python
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.re_eval_conll04_ipa_f1 import _entity_to_ipa, _parse_triples  # noqa: E402


FILES = {
    "SFT": Path("/root/autodl-tmp/MWX-Swift/eval_results/CoNLL04/sft/CoNLL04_sft_test_20260430-211817.jsonl"),
    "GRPO": Path("/root/autodl-tmp/MWX-Swift/eval_results/CoNLL04/grpo/CoNLL04_grpo_test_20260430-212501.jsonl"),
}


def ipa_key(triple):
    head, relation, tail = triple
    return (
        _entity_to_ipa(head, strip_stress=True),
        "".join(relation.strip().lower().split()),
        _entity_to_ipa(tail, strip_stress=True),
    )


def fmt(triple):
    return f"{triple[0]}##{triple[1]}##{triple[2]}"


def main():
    for name, path in FILES.items():
        print(f"===== {name} =====")
        found = 0
        with path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                preds = _parse_triples(row.get("response", ""))
                golds = _parse_triples(row.get("labels", ""))
                gold_exact = set(golds)
                gold_by_ipa = {}
                for gold in golds:
                    gold_by_ipa.setdefault(ipa_key(gold), []).append(gold)

                for pred in preds:
                    if pred in gold_exact:
                        continue
                    matches = gold_by_ipa.get(ipa_key(pred), [])
                    for gold in matches:
                        if pred == gold:
                            continue
                        found += 1
                        print(f"[row {idx}]")
                        print(f"pred: {fmt(pred)}")
                        print(f"gold: {fmt(gold)}")
                        print(
                            "pred_ipa: "
                            f"{_entity_to_ipa(pred[0], strip_stress=True)} ## {pred[1]} ## "
                            f"{_entity_to_ipa(pred[2], strip_stress=True)}"
                        )
                        print(
                            "gold_ipa: "
                            f"{_entity_to_ipa(gold[0], strip_stress=True)} ## {gold[1]} ## "
                            f"{_entity_to_ipa(gold[2], strip_stress=True)}"
                        )
                        print()
                        if found >= 30:
                            break
                    if found >= 30:
                        break
                if found >= 30:
                    break
        print(f"matched_extra_examples: {found}")


if __name__ == "__main__":
    main()
