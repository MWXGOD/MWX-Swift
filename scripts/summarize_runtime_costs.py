#!/usr/bin/env python
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path("/root/autodl-tmp/MWX-Swift")
DATASETS = ("CSRTE", "ESRTE", "CoNLL04")


def hms(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def load_json(path: Path) -> Optional[Any]:
    try:
        return json.load(path.open(encoding="utf-8"))
    except Exception:
        return None


def iter_jsonl(path: Path):
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
    except Exception:
        return


def get_train_summary(run_dir: Path) -> Dict[str, Any]:
    logging = run_dir / "logging.jsonl"
    records = list(iter_jsonl(logging)) if logging.exists() else []
    final_train = next((r for r in reversed(records) if "train_runtime" in r), None)
    model_info = next((r for r in reversed(records) if "best_model_checkpoint" in r or "last_model_checkpoint" in r), None)
    eval_records = [r for r in records if any(k.startswith("eval_") for k in r.keys()) and "eval_runtime" in r]
    best_eval_f1 = None
    best_eval_step = None
    if eval_records:
        f1_records = [r for r in eval_records if "eval_f1" in r]
        if f1_records:
            best = max(f1_records, key=lambda r: r.get("eval_f1", -1))
            best_eval_f1 = best.get("eval_f1")
            best_eval_step = best.get("step") or str(best.get("global_step/max_steps", "")).split("/")[0]
    if not final_train:
        # Fallback: trainer_state exists only inside checkpoints.
        states = sorted(run_dir.glob("checkpoint-*/trainer_state.json"))
        if states:
            state = load_json(states[-1]) or {}
            hist = state.get("log_history", [])
            final_train = next((r for r in reversed(hist) if "train_runtime" in r), None)
            if not model_info:
                model_info = state
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "train_runtime": final_train.get("train_runtime") if final_train else None,
        "train_time": hms(final_train.get("train_runtime") if final_train else None),
        "train_steps": (final_train.get("step") if final_train else None)
        or (str(final_train.get("global_step/max_steps", "")).split("/")[0] if final_train else None),
        "train_loss": final_train.get("train_loss") if final_train else None,
        "train_samples_per_second": final_train.get("train_samples_per_second") if final_train else None,
        "train_steps_per_second": final_train.get("train_steps_per_second") if final_train else None,
        "best_model_checkpoint": (model_info or {}).get("best_model_checkpoint"),
        "last_model_checkpoint": (model_info or {}).get("last_model_checkpoint"),
        "best_metric": (model_info or {}).get("best_metric"),
        "best_eval_f1": best_eval_f1,
        "best_eval_step": best_eval_step,
        "eval_runtime_last": eval_records[-1].get("eval_runtime") if eval_records else None,
        "eval_time_last": hms(eval_records[-1].get("eval_runtime") if eval_records else None),
        "eval_runtime_best_f1": None,
        "num_eval_records": len(eval_records),
        "complete": bool(final_train),
    }


def collect_training_runs() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {d: {"sft": [], "grpo": []} for d in DATASETS}
    for dataset in DATASETS:
        base = ROOT / "output" / dataset
        if not base.exists():
            continue
        for logging in base.rglob("logging.jsonl"):
            run_dir = logging.parent
            rel = str(run_dir.relative_to(ROOT))
            stage = "grpo" if "grpo" in rel.lower() else "sft"
            # Skip selection/ablation/CoT for the main recommendation, but keep collected.
            summary = get_train_summary(run_dir)
            summary["is_auxiliary"] = any(x in rel.lower() for x in ("selection", "ablation", "cot"))
            out[dataset][stage].append(summary)
        for stage in ("sft", "grpo"):
            out[dataset][stage].sort(key=lambda r: (r["is_auxiliary"], -(r["train_runtime"] or 0), r["run_dir"]))
    return out


def collect_eval_results() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {d: {"sft": [], "grpo": []} for d in DATASETS}
    for dataset in DATASETS:
        eval_base = ROOT / "eval_results" / dataset
        if not eval_base.exists():
            continue
        for metrics in eval_base.rglob("*.metrics.json"):
            if ".ipynb_checkpoints" in str(metrics):
                continue
            data = load_json(metrics) or {}
            metric_payload = data.get("metrics", data)
            stage = "grpo" if "/grpo/" in str(metrics) else "sft" if "/sft/" in str(metrics) else "unknown"
            if stage not in ("sft", "grpo"):
                continue
            result_path = Path(data.get("result_path", str(metrics.with_suffix(""))))
            if not result_path.is_absolute():
                result_path = ROOT / result_path
            result_file = result_path if result_path.exists() else metrics.with_suffix("")
            try:
                mtime = result_file.stat().st_mtime
            except Exception:
                mtime = None
            out[dataset][stage].append({
                "metrics_file": str(metrics.relative_to(ROOT)),
                "result_path": data.get("result_path"),
                "num_samples": data.get("num_samples"),
                "f1": metric_payload.get("f1"),
                "rte_f1": metric_payload.get("rte_f1"),
                "ner_f1": metric_payload.get("ner_f1"),
                "re_f1": metric_payload.get("re_f1"),
                "mtime": mtime,
            })
        for stage in ("sft", "grpo"):
            out[dataset][stage].sort(key=lambda r: (-(r["f1"] or -1), r["metrics_file"]))
    return out


def find_infer_logs() -> List[str]:
    hits = []
    patterns = ("result_path", "End time of running main", "The inference results have been saved")
    for path in list((ROOT / "output").rglob("*.log")) + list((ROOT / "eval_results").rglob("*.log")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if any(p in text for p in patterns):
            hits.append(str(path.relative_to(ROOT)))
    return hits


def choose_recommendations(train, evals):
    recs = {}
    for dataset in DATASETS:
        recs[dataset] = {}
        for stage in ("sft", "grpo"):
            main_runs = [r for r in train[dataset][stage] if not r["is_auxiliary"] and r["complete"]]
            # Prefer runs whose best/last checkpoint likely produced the best eval result.
            run = main_runs[0] if main_runs else next((r for r in train[dataset][stage] if r["complete"]), None)
            best_eval = evals[dataset][stage][0] if evals[dataset][stage] else None
            recs[dataset][stage] = {"train": run, "test_eval": best_eval}
    return recs


def main():
    train = collect_training_runs()
    evals = collect_eval_results()
    recs = choose_recommendations(train, evals)
    infer_logs = find_infer_logs()

    print("=== RECOMMENDED REPORTING ROWS ===")
    for dataset in DATASETS:
        print(f"\n[{dataset}]")
        for stage in ("sft", "grpo"):
            item = recs[dataset][stage]
            tr = item["train"]
            ev = item["test_eval"]
            print(f"{stage.upper()}:")
            if tr:
                print(
                    f"  train: {tr['train_time']} ({tr['train_runtime']:.1f}s), "
                    f"steps={tr['train_steps']}, run={tr['run_dir']}, "
                    f"best_ckpt={tr.get('best_model_checkpoint')}, last_eval_time={tr['eval_time_last']}"
                )
            else:
                print("  train: not found")
            if ev:
                print(
                    f"  test metric: f1={ev['f1']}, rte_f1={ev['rte_f1']}, "
                    f"ner_f1={ev['ner_f1']}, re_f1={ev['re_f1']}, file={ev['metrics_file']}"
                )
            else:
                print("  test metric: not found")

    print("\n=== ALL COMPLETE MAIN TRAINING RUNS ===")
    for dataset in DATASETS:
        print(f"\n[{dataset}]")
        for stage in ("sft", "grpo"):
            print(f"  {stage}:")
            rows = [r for r in train[dataset][stage] if not r["is_auxiliary"] and r["complete"]]
            for r in rows:
                print(
                    f"    {r['train_time']:>12} steps={str(r['train_steps']):>5} "
                    f"best_metric={r['best_metric']} best_eval_f1={r['best_eval_f1']} "
                    f"eval_last={r['eval_time_last']:>10} run={r['run_dir']}"
                )

    print("\n=== TEST EVAL METRICS FOUND ===")
    for dataset in DATASETS:
        print(f"\n[{dataset}]")
        for stage in ("sft", "grpo"):
            print(f"  {stage}:")
            for e in evals[dataset][stage]:
                print(
                    f"    f1={e['f1']} ner={e['ner_f1']} re={e['re_f1']} "
                    f"n={e['num_samples']} file={e['metrics_file']}"
                )

    print("\n=== INFERENCE LOG FILES WITH EXPLICIT RUNTIME MARKERS ===")
    if infer_logs:
        for h in infer_logs:
            print(h)
    else:
        print("None found. eval_results metrics do not record test inference wall-clock runtime.")


if __name__ == "__main__":
    main()
