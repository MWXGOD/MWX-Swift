#!/usr/bin/env python
import json
from pathlib import Path


RUNS = [
    "output/CSRTE/Qwen2-Audio-7B-grpo/v3-20260501-205036",
    "output/ESRTE/Qwen2-Audio-7B-grpo/v3-20260501-205038",
    "output/CSRTE/Qwen2-Audio-7B/v4-20260429-225820",
    "output/ESRTE/Qwen2-Audio-7B/v3-20260429-225822",
    "output/CoNLL04/Qwen2-Audio-7B/v2-20260429-225818",
    "output/CoNLL04/Qwen2-Audio-7B-grpo/v10-20260430-120054",
]


def hms(seconds):
    if seconds is None:
        return "-"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def read_records(path):
    records = []
    if not path.exists():
        return records
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            pass
    return records


def main():
    for run in RUNS:
        path = Path(run) / "logging.jsonl"
        print("---", run, "exists", path.exists())
        records = read_records(path)
        train = next((r for r in reversed(records) if "train_runtime" in r), None)
        info = next((r for r in reversed(records) if "best_model_checkpoint" in r or "last_model_checkpoint" in r), None)
        evals = [r for r in records if "eval_runtime" in r]
        if train:
            print("train_runtime", train.get("train_runtime"), hms(train.get("train_runtime")))
            print("train_steps", train.get("step") or train.get("global_step/max_steps"))
            print("train_loss", train.get("train_loss"))
        else:
            print("train_runtime", None)
        if info:
            print("best_model_checkpoint", info.get("best_model_checkpoint"))
            print("last_model_checkpoint", info.get("last_model_checkpoint"))
            print("best_metric", info.get("best_metric"))
        print("eval_count", len(evals))
        if evals:
            print("eval_last_runtime", evals[-1].get("eval_runtime"), hms(evals[-1].get("eval_runtime")))
            print("eval_last_step", evals[-1].get("step") or evals[-1].get("global_step/max_steps"))
        print()


if __name__ == "__main__":
    main()
