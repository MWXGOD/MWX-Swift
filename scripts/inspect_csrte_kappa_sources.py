#!/usr/bin/env python
import json
import re
from pathlib import Path


ROOTS = [Path("/root/autodl-tmp/MWX-Swift"), Path("/home/muwenxuan/data")]
CANDIDATE_RE = re.compile(
    r"(annot|annotation|label.?studio|agreement|kappa|raw|review|reviewer|completed_by|result)",
    re.I,
)
KEY_PATTERNS = (
    "annotations",
    "completed_by",
    "annotator",
    "reviewer",
    "agreement",
    "kappa",
    "labelstudio",
    "label_studio",
)


def preview_json(path: Path):
    print(f"\nFILE {path} exists={path.exists()} size={path.stat().st_size if path.exists() else None}")
    if not path.exists():
        return
    try:
        data = json.load(path.open(encoding="utf-8"))
    except Exception as e:
        print("load_error", type(e).__name__, e)
        return
    print("type", type(data).__name__, "len", len(data) if hasattr(data, "__len__") else None)
    if isinstance(data, list) and data:
        first = data[0]
    elif isinstance(data, dict) and data:
        first = next(iter(data.values()))
    else:
        first = data
    print("first_type", type(first).__name__)
    if isinstance(first, dict):
        print("first_keys", list(first.keys()))
        print("first_preview", {k: str(v)[:180] for k, v in list(first.items())[:8]})
    else:
        print("first_preview", str(first)[:500])


def main():
    print("--- candidate files ---")
    printed = 0
    for root in ROOTS:
        for path in root.rglob("*"):
            if path.is_file() and CANDIDATE_RE.search(str(path)):
                print(path)
                printed += 1
                if printed >= 250:
                    break
        if printed >= 250:
            break
    print("candidate_count_printed", printed)

    print("--- CSRTE json structures ---")
    for path in [
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/train.json"),
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/dev.json"),
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/test.json"),
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/train_.json"),
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/dev_.json"),
        Path("/home/muwenxuan/data/SRTE_data/CSRTE/test_.json"),
    ]:
        preview_json(path)

    print("--- key scan in CSRTE json/jsonl ---")
    for path in Path("/home/muwenxuan/data/SRTE_data/CSRTE").rglob("*"):
        if not path.is_file() or path.suffix.lower() not in (".json", ".jsonl"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")[:200000].lower()
        except Exception:
            continue
        hits = [key for key in KEY_PATTERNS if key in text]
        if hits:
            print(path, hits)


if __name__ == "__main__":
    main()
