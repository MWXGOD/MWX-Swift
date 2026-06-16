#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swift.metrics.triple_f1 import compute_triple_f1_from_texts  # noqa: E402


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


def _default_metrics_path(result_path: Path) -> Path:
    if result_path.suffix:
        return result_path.with_suffix(".metrics.json")
    return result_path.with_name(f"{result_path.name}.metrics.json")


def parse_args():
    parser = argparse.ArgumentParser(description="Compute SpeechRE triple-F1 from swift infer JSONL results.")
    parser.add_argument("--result_path", required=True, help="Path to swift infer result JSONL.")
    parser.add_argument(
        "--label_path",
        default=None,
        help="Optional JSONL dataset path used to recover labels/solution when result rows do not contain them.",
    )
    parser.add_argument("--metrics_path", default=None, help="Path to write metrics JSON. Defaults beside result_path.")
    parser.add_argument("--print_samples", type=int, default=0, help="Print the first N prediction/label pairs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_path = Path(args.result_path)
    if not result_path.exists():
        raise FileNotFoundError(f"result_path does not exist: {result_path}")

    rows = _read_jsonl(result_path)
    label_rows = None
    if args.label_path:
        label_path = Path(args.label_path)
        if not label_path.exists():
            raise FileNotFoundError(f"label_path does not exist: {label_path}")
        label_rows = _read_jsonl(label_path)
        if len(label_rows) != len(rows):
            raise ValueError(
                f"label_path row count mismatch: result has {len(rows)} rows, "
                f"label_path has {len(label_rows)} rows"
            )

    preds, labels = [], []
    missing_label_indices = []
    for idx, row in enumerate(rows):
        preds.append(row.get("response", ""))
        label = _extract_label(row)
        if label is None and label_rows is not None:
            label = _extract_label(label_rows[idx])
        labels.append(label)
        if label is None:
            missing_label_indices.append(idx)

    if missing_label_indices:
        preview = ", ".join(str(i) for i in missing_label_indices[:10])
        raise ValueError(f"Missing labels/solution for {len(missing_label_indices)} rows. First indices: {preview}")

    metrics = compute_triple_f1_from_texts(preds, labels)
    payload = {
        "result_path": str(result_path),
        "label_path": str(args.label_path) if args.label_path else None,
        "num_samples": len(rows),
        "metrics": metrics,
    }

    metrics_path = Path(args.metrics_path) if args.metrics_path else _default_metrics_path(result_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if args.print_samples > 0:
        for idx, (pred, label) in enumerate(zip(preds[:args.print_samples], labels[:args.print_samples])):
            print(f"[sample {idx}] pred: {pred}")
            print(f"[sample {idx}] label: {label}")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
